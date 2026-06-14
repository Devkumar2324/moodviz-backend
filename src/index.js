require('dotenv').config()
const express = require('express')
const cors = require('cors')
const helmet = require('helmet')
const rateLimit = require('express-rate-limit')
const http = require('http')
const WebSocket = require('ws')
const multer = require('multer')
const { analyzeMoodWithHuggingFace, analyzeMoodFallback } = require('./moodAnalyzer')

const app = express()
const server = http.createServer(app)
const wss = new WebSocket.Server({ server })

const PORT = process.env.PORT || 4000
const NODE_ENV = process.env.NODE_ENV || 'development'

// Comma-separated list of allowed frontend origins, e.g.
// FRONTEND_URL=https://moodviz.vercel.app,https://moodviz-staging.vercel.app
const ALLOWED_ORIGINS = (process.env.FRONTEND_URL || 'http://localhost:3000')
  .split(',')
  .map(s => s.trim())
  .filter(Boolean)

// ── Security & middleware ───────────────────────────────────────────────────

app.set('trust proxy', 1) // needed on Railway/Fly/Heroku for correct rate-limit IPs

app.use(helmet({
  crossOriginResourcePolicy: { policy: 'cross-origin' },
}))

app.use(cors({
  origin: (origin, callback) => {
    // Allow non-browser requests (no Origin header) — health checks, curl, etc.
    if (!origin) return callback(null, true)

    const isAllowed = ALLOWED_ORIGINS.includes(origin)
      || origin.endsWith('.vercel.app') // any Vercel preview/production deploy
      || origin === 'http://localhost:3000'

    if (isAllowed) {
      callback(null, true)
    } else {
      callback(new Error(`Origin ${origin} not allowed by CORS`))
    }
  },
}))

app.use(express.json())

// Rate limit the analyze endpoint — protects your HuggingFace quota & server
const analyzeLimiter = rateLimit({
  windowMs: 60 * 1000, // 1 minute
  max: 15,             // 15 uploads per minute per IP
  standardHeaders: true,
  legacyHeaders: false,
  message: { error: 'Too many requests — please wait a moment and try again.' },
})

// File upload — store in memory (max 50MB)
const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 50 * 1024 * 1024 },
  fileFilter: (req, file, cb) => {
    if (file.mimetype.startsWith('audio/') || file.mimetype === 'application/octet-stream') {
      cb(null, true)
    } else {
      cb(new Error('Only audio files are allowed'))
    }
  },
})

// ── REST API ──────────────────────────────────────────────────────────────────

app.get('/health', (req, res) => {
  res.json({ status: 'ok', version: '1.0.0' })
})

app.post('/api/analyze', analyzeLimiter, upload.single('audio'), async (req, res) => {
  if (!req.file) {
    return res.status(400).json({ error: 'No audio file provided' })
  }

  try {
    console.log(`Analyzing: ${req.file.originalname} (${(req.file.size / 1024).toFixed(0)}KB)`)

    let result
    const hfToken = process.env.HUGGINGFACE_API_KEY

    if (hfToken) {
      result = await analyzeMoodWithHuggingFace(req.file.buffer, hfToken)
    } else {
      console.warn('No HuggingFace API key — using audio heuristic analysis')
      result = await analyzeMoodFallback(req.file.buffer)
      result.fallback = true
    }

    console.log('Mood result:', result)

    // Broadcast to all WebSocket clients
    broadcastBeat({ type: 'mood', ...result })

    res.json(result)
  } catch (err) {
    console.error('Analysis error:', err.message)
    // Still return a usable result rather than failing the request
    const fallback = await analyzeMoodFallback(req.file?.buffer || Buffer.alloc(0))
    res.json({ ...fallback, fallback: true })
  }
})

// ── WebSocket ─────────────────────────────────────────────────────────────────

const clients = new Set()

wss.on('connection', (ws, req) => {
  clients.add(ws)
  console.log(`WS client connected (${clients.size} total)`)

  ws.send(JSON.stringify({ type: 'connected', message: 'MoodViz WebSocket ready' }))

  ws.on('message', (raw) => {
    try {
      const data = JSON.parse(raw.toString())
      // Relay beat events to all other clients (for future multi-user sync)
      if (data.type === 'beat') {
        broadcastBeat(data, ws)
      }
    } catch {
      // ignore
    }
  })

  ws.on('close', () => {
    clients.delete(ws)
    console.log(`WS client disconnected (${clients.size} total)`)
  })

  ws.on('error', () => clients.delete(ws))
})

function broadcastBeat(data, exclude = null) {
  const msg = JSON.stringify(data)
  clients.forEach(client => {
    if (client !== exclude && client.readyState === WebSocket.OPEN) {
      client.send(msg)
    }
  })
}

// ── Error handling ────────────────────────────────────────────────────────────

// 404 for unknown routes
app.use((req, res) => {
  res.status(404).json({ error: 'Not found' })
})

// Central error handler — must have 4 args for Express to recognize it
app.use((err, req, res, next) => {
  if (err.message?.includes('CORS')) {
    return res.status(403).json({ error: 'Origin not allowed' })
  }
  if (err.code === 'LIMIT_FILE_SIZE') {
    return res.status(413).json({ error: 'File too large — max 50MB' })
  }
  console.error('Unhandled error:', err.message)
  res.status(500).json({ error: NODE_ENV === 'production' ? 'Internal server error' : err.message })
})

// Graceful shutdown
process.on('SIGTERM', () => {
  console.log('SIGTERM received — shutting down gracefully')
  server.close(() => process.exit(0))
})

server.listen(PORT, () => {
  console.log(`\n🎵 MoodViz Backend running on port ${PORT}`)
  console.log(`   REST API: http://localhost:${PORT}`)
  console.log(`   WebSocket: ws://localhost:${PORT}`)
  console.log(`   HuggingFace: ${process.env.HUGGINGFACE_API_KEY ? '✅ Configured' : '⚠️  Not set (using fallback)'}`)
  console.log('')
})
