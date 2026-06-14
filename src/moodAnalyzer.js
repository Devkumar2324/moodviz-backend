const fetch = require('node-fetch')

// ── Mood profiles (unchanged) ─────────────────────────────────────────────────
const EMOTION_TO_MOOD = {
  ang: 'tense', hap: 'happy', neu: 'calm', sad: 'sad',
  happy: 'happy', joy: 'happy', surprised: 'energetic', excited: 'energetic',
  angry: 'tense', fear: 'tense', disgust: 'tense', sadness: 'sad',
  neutral: 'calm', calm: 'calm', boredom: 'melancholic',
}

const MOOD_PROFILE = {
  happy:       { energy: 0.80, valence: 0.85, tension: 0.15 },
  energetic:   { energy: 0.92, valence: 0.68, tension: 0.55 },
  sad:         { energy: 0.28, valence: 0.18, tension: 0.30 },
  melancholic: { energy: 0.35, valence: 0.22, tension: 0.45 },
  tense:       { energy: 0.85, valence: 0.22, tension: 0.88 },
  calm:        { energy: 0.25, valence: 0.70, tension: 0.10 },
}

const VALID_MOODS = Object.keys(MOOD_PROFILE)

// ── Groq AI analysis (replaces HuggingFace, same function signature) ──────────
async function analyzeMoodWithHuggingFace(audioBuffer, apiKey) {
  // Use GROQ_API_KEY if provided, otherwise fall back to the passed apiKey (HF key)
  const groqKey = process.env.GROQ_API_KEY || apiKey

  // Extract audio features from raw buffer (same logic as fallback)
  const bytes = new Uint8Array(audioBuffer)
  const sampleCount = Math.min(bytes.length, 10000)
  const step = Math.floor(bytes.length / sampleCount)

  let sum = 0, variance = 0, zeroCrossings = 0
  const samples = []

  for (let i = 0; i < sampleCount; i++) {
    const v = bytes[i * step]
    samples.push(v)
    sum += v
  }

  const mean = sum / sampleCount
  for (let i = 0; i < samples.length; i++) {
    variance += Math.pow(samples[i] - mean, 2)
    if (i > 0 && ((samples[i] > 128) !== (samples[i - 1] > 128))) zeroCrossings++
  }

  variance = variance / sampleCount
  const stdDev = Math.sqrt(variance)
  const energyScore = Math.min(1, stdDev / 80)
  const zcr = zeroCrossings / sampleCount
  const fileSizeKB = Math.round(audioBuffer.length / 1024)

  // Send features to Groq for intelligent mood classification
  const prompt = `You are an expert music mood analyzer. Based on these audio signal features, classify the mood.

Audio Features:
- Energy Score: ${energyScore.toFixed(3)} (0=silent, 1=very loud)
- Zero Crossing Rate: ${zcr.toFixed(3)} (0=low frequency, 1=high frequency/noisy)
- Standard Deviation: ${stdDev.toFixed(2)}
- File Size: ${fileSizeKB}KB

Classification Rules:
- High energy (>0.7) + high ZCR (>0.3) = tense
- High energy (>0.6) + low ZCR = energetic
- Medium energy (0.45-0.65) + low ZCR = happy
- Low energy (<0.25) + low ZCR = calm
- Low energy (<0.35) + medium ZCR = sad
- Low energy + high ZCR = melancholic

Respond with ONLY a valid JSON object, no markdown, no extra text:
{"label":"<mood>","confidence":<0.0-1.0>,"reasoning":"<one sentence>"}

Valid moods only: happy, energetic, sad, melancholic, tense, calm`

  const response = await fetch('https://api.groq.com/openai/v1/chat/completions', {
    method: 'POST',
    headers: {
      'Authorization': `Bearer ${groqKey}`,
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      model: 'llama-3.3-70b-versatile',
      messages: [{ role: 'user', content: prompt }],
      max_tokens: 150,
      temperature: 0.3,
    }),
  })

  if (!response.ok) {
    const text = await response.text()
    if (response.status === 401 || response.status === 403) {
      throw new Error(`Groq AUTH FAILED (${response.status}) — check your GROQ_API_KEY. Details: ${text}`)
    }
    throw new Error(`Groq API error ${response.status}: ${text}`)
  }

  const data = await response.json()
  const content = data.choices[0]?.message?.content?.trim()
  if (!content) throw new Error('Empty response from Groq')

  // Strip markdown fences if Groq adds them despite instructions
  const clean = content.replace(/```json|```/g, '').trim()
  const parsed = JSON.parse(clean)

  const label = VALID_MOODS.includes(parsed.label) ? parsed.label : 'calm'
  const profile = MOOD_PROFILE[label]

  return {
    label,
    rawEmotion: label,
    confidence: parsed.confidence ?? 0.75,
    source: 'groq-ai',
    model: 'llama-3.3-70b-versatile',
    reasoning: parsed.reasoning,
    predictions: [{ emotion: label, score: parsed.confidence ?? 0.75 }],
    ...profile,
  }
}

// ── Fallback: local heuristic (unchanged) ─────────────────────────────────────
async function analyzeMoodFallback(audioBuffer) {
  await new Promise(r => setTimeout(r, 800))

  if (!audioBuffer || audioBuffer.length < 100) {
    return buildResult('calm', 0.6)
  }

  const bytes = new Uint8Array(audioBuffer)
  const sampleCount = Math.min(bytes.length, 10000)
  const step = Math.floor(bytes.length / sampleCount)

  let sum = 0, variance = 0, zeroCrossings = 0
  let prev = 128
  const samples = []

  for (let i = 0; i < sampleCount; i++) {
    const v = bytes[i * step]
    samples.push(v)
    sum += v
  }

  const mean = sum / sampleCount
  for (let i = 0; i < samples.length; i++) {
    variance += Math.pow(samples[i] - mean, 2)
    if (i > 0 && ((samples[i] > 128) !== (samples[i - 1] > 128))) zeroCrossings++
  }

  variance = variance / sampleCount
  const stdDev = Math.sqrt(variance)
  const energyScore = Math.min(1, stdDev / 80)
  const zcr = zeroCrossings / sampleCount

  let label
  if (energyScore > 0.7 && zcr > 0.3)       label = 'tense'
  else if (energyScore > 0.6)                label = 'energetic'
  else if (energyScore > 0.45 && zcr < 0.2) label = 'happy'
  else if (energyScore < 0.25 && zcr < 0.15) label = 'calm'
  else if (energyScore < 0.35)               label = 'sad'
  else                                        label = 'melancholic'

  return buildResult(label, 0.65 + Math.random() * 0.2)
}

function buildResult(label, confidence) {
  const profile = MOOD_PROFILE[label]
  return {
    label,
    confidence: Math.round(confidence * 100) / 100,
    rawEmotion: label,
    source: 'local-heuristic',
    ...profile,
  }
}

// ── Exports (identical to original — index.js needs zero changes) ─────────────
module.exports = { analyzeMoodWithHuggingFace, analyzeMoodFallback }
