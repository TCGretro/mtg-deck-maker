import { useEffect, useRef, useState } from 'react'
import cvModule from '@techstark/opencv-js'
import './App.css'

const categories = [
  'クリーチャー',
  'インスタント・ソーサリー',
  'エンチャント・アーティファクト',
  'プレインズウォーカー・バトル',
  '土地',
  'サイドボード',
]
　
const CARD_WIDTH = 744
const CARD_HEIGHT = 1039
const DETECT_WIDTH = 640
const TARGET_ZOOM = 1

// MTGカード比率 (63:88) に合わせたガイド枠の最大占有率
const GUIDE_MAX_WIDTH_RATIO = 0.65
const GUIDE_MAX_HEIGHT_RATIO = 0.80
const CARD_ASPECT = 63 / 88 // 幅 / 高さ

// 枠内にカードが置かれたとみなす基準（スリーブ有無に関係なく変化と静止で検知）
const MIN_EDGE_RATIO = 0.035
const MIN_LUMA_DROP_FROM_WHITE = 18
const MAX_WHITE_MEAN_LUMA = 215

// 静止判定の許容変化量
const MAX_EDGE_DIFF = 0.025
const MAX_LUMA_DIFF = 8
// 静止とみなす継続時間（ms）と撮影後のクールタイム（ms）
const STABLE_MS = 750
const COOLDOWN_MS = 1000

let cvPromise

function getOpenCV() {
  if (!cvPromise) {
    cvPromise = (async () => {
      if (cvModule instanceof Promise) return await cvModule
      if (cvModule.Mat) return cvModule

      await new Promise(resolve => {
        cvModule.onRuntimeInitialized = resolve
      })

      return cvModule
    })()
  }

  return cvPromise
}

function getGuideRect(frameWidth, frameHeight) {
  const maxWidth = frameWidth * GUIDE_MAX_WIDTH_RATIO
  const maxHeight = frameHeight * GUIDE_MAX_HEIGHT_RATIO

  // MTGカード比率 (63:88) を維持しつつ縦持ち・横持ちどちらでも枠内に収める
  const guideWidth = Math.round(Math.min(maxWidth, maxHeight * CARD_ASPECT))
  const guideHeight = Math.round(guideWidth / CARD_ASPECT)

  const x = Math.max(0, Math.round((frameWidth - guideWidth) / 2))
  const y = Math.max(0, Math.round((frameHeight - guideHeight) / 2))

  return {
    x,
    y,
    width: Math.min(guideWidth, frameWidth - x),
    height: Math.min(guideHeight, frameHeight - y),
  }
}

function measureGuideArea(cv, video, workCanvas, baselineLuma) {
  const width = DETECT_WIDTH
  const height = Math.round((video.videoHeight * width) / video.videoWidth)

  workCanvas.width = width
  workCanvas.height = height

  const source = new cv.Mat(height, width, cv.CV_8UC4)
  const gray = new cv.Mat()
  const blurred = new cv.Mat()
  const edges = new cv.Mat()

  try {
    const context = workCanvas.getContext('2d', { willReadFrequently: true })
    context.drawImage(video, 0, 0, width, height)

    const image = context.getImageData(0, 0, width, height)
    source.data.set(image.data)

    cv.cvtColor(source, gray, cv.COLOR_RGBA2GRAY)
    cv.GaussianBlur(gray, blurred, new cv.Size(5, 5), 0)
    cv.Canny(blurred, edges, 30, 100)

    const rect = getGuideRect(width, height)
    const roiEdges = edges.roi(
      new cv.Rect(rect.x, rect.y, rect.width, rect.height)
    )
    const roiGray = gray.roi(
      new cv.Rect(rect.x, rect.y, rect.width, rect.height)
    )

    let edgePixels = 0
    for (let i = 0; i < roiEdges.data.length; i++) {
      if (roiEdges.data[i] > 0) edgePixels++
    }

    let lumaSum = 0
    for (let i = 0; i < roiGray.data.length; i++) {
      lumaSum += roiGray.data[i]
    }

    const totalPixels = Math.max(rect.width * rect.height, 1)
    const edgeRatio = edgePixels / totalPixels
    const meanLuma = lumaSum / totalPixels

    roiEdges.delete()
    roiGray.delete()

    const referenceLuma = baselineLuma ?? MAX_WHITE_MEAN_LUMA
    const lumaDrop = referenceLuma - meanLuma
    const hasCard =
      edgeRatio >= MIN_EDGE_RATIO ||
      (lumaDrop >= MIN_LUMA_DROP_FROM_WHITE && edgeRatio >= MIN_EDGE_RATIO * 0.6)

    return {
      rect,
      edgeRatio,
      meanLuma,
      hasCard,
    }
  } finally {
    source.delete()
    gray.delete()
    blurred.delete()
    edges.delete()
  }
}

function cropGuideCard(video, fullCanvas, resultCanvas) {
  const rect = getGuideRect(video.videoWidth, video.videoHeight)

  fullCanvas.width = video.videoWidth
  fullCanvas.height = video.videoHeight

  const fullCtx = fullCanvas.getContext('2d', { willReadFrequently: true })
  fullCtx.drawImage(video, 0, 0, fullCanvas.width, fullCanvas.height)

  resultCanvas.width = CARD_WIDTH
  resultCanvas.height = CARD_HEIGHT

  const resCtx = resultCanvas.getContext('2d')
  resCtx.clearRect(0, 0, CARD_WIDTH, CARD_HEIGHT)
  resCtx.drawImage(
    fullCanvas,
    rect.x,
    rect.y,
    rect.width,
    rect.height,
    0,
    0,
    CARD_WIDTH,
    CARD_HEIGHT
  )

  return resultCanvas.toDataURL('image/jpeg', 0.96)
}

async function trySetZoom(stream, targetZoom = TARGET_ZOOM) {
  const track = stream.getVideoTracks()[0]
  if (!track || typeof track.getCapabilities !== 'function') return

  try {
    const capabilities = track.getCapabilities()
    if (capabilities.zoom) {
      const clampedZoom = Math.min(
        Math.max(targetZoom, capabilities.zoom.min),
        capabilities.zoom.max
      )
      await track.applyConstraints({
        advanced: [{ zoom: clampedZoom }],
      })
    }
  } catch {
    // ズーム非対応の端末・ブラウザでは無視
  }
}

const DB_NAME = 'mtg-deck-maker'
const STORE_NAME = 'deck-data'

function openDeckDB() {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(DB_NAME, 1)

    request.onupgradeneeded = () => {
      request.result.createObjectStore(STORE_NAME)
    }

    request.onsuccess = () => resolve(request.result)
    request.onerror = () => reject(request.error)
  })
}

async function saveDeckData(data) {
  const db = await openDeckDB()

  return new Promise((resolve, reject) => {
    const transaction = db.transaction(STORE_NAME, 'readwrite')
    transaction.objectStore(STORE_NAME).put(data, 'current')

    transaction.oncomplete = () => {
      db.close()
      resolve()
    }

    transaction.onerror = () => {
      db.close()
      reject(transaction.error)
    }
  })
}

async function loadDeckData() {
  const db = await openDeckDB()

  return new Promise((resolve, reject) => {
    const transaction = db.transaction(STORE_NAME, 'readonly')
    const request = transaction.objectStore(STORE_NAME).get('current')

    request.onsuccess = () => {
      db.close()
      resolve(request.result)
    }

    request.onerror = () => {
      db.close()
      reject(request.error)
    }
  })
}

function App() {
  const [deckName, setDeckName] = useState('')
  const [category, setCategory] = useState(categories[0])
  const [cards, setCards] = useState([])
  const [deckLoaded, setDeckLoaded] = useState(false)
  const [cameraOn, setCameraOn] = useState(false)
  const [cameraError, setCameraError] = useState('')
  const [scanStatus, setScanStatus] = useState('カメラ停止中')
  const [cvReady, setCvReady] = useState(false)
  const [flash, setFlash] = useState(false)
  const [videoElementKey, setVideoElementKey] = useState(0)
  const videoElementReadyRef = useRef(null)


  const audioContextRef = useRef(null)
  const fileInputRef = useRef(null)
  const videoRef = useRef(null)
  const overlayRef = useRef(null)
  const streamRef = useRef(null)
  const timerRef = useRef(null)
  const cooldownRef = useRef(null)
  const stableRef = useRef(null)
  const baselineLumaRef = useRef(null)
  const lockedRef = useRef(false)
  const removedSinceRef = useRef(null)
  const cvRef = useRef(null)
  const categoryRef = useRef(category)

  const detectCanvasRef = useRef(null)
  const fullCanvasRef = useRef(null)
  const resultCanvasRef = useRef(null)

  // 起動のたびに作り直した video 要素を取得する
  useEffect(() => {
    if (!videoElementReadyRef.current || !videoRef.current) return

    const resolveVideo = videoElementReadyRef.current
    videoElementReadyRef.current = null
    resolveVideo(videoRef.current)
  }, [videoElementKey])

  // カメラ起動後の表示状態を確認する診断処理
  useEffect(() => {
    if (!cameraOn) return

    requestAnimationFrame(() => {
      const video = videoRef.current
      if (!video) return

      console.log(
        '映像の表示サイズ:',
        video.getBoundingClientRect().width,
        video.getBoundingClientRect().height
      )

      console.log(
        '画面枠のサイズ:',
        video.parentElement.getBoundingClientRect().width,
        video.parentElement.getBoundingClientRect().height
      )
      console.log(
  '映像の表示設定:',
  window.getComputedStyle(video).objectFit,
  window.getComputedStyle(video).width,
  window.getComputedStyle(video).height
)
      console.log(
  '映像の実際の描画状態:',
  video.readyState,
  video.videoWidth,
  video.videoHeight,
  video.paused
)
      console.log(
  '映像の変形設定:',
  window.getComputedStyle(video).transform,
  window.getComputedStyle(video).objectPosition
)
      console.log(
  '映像の親要素:',
  window.getComputedStyle(video.parentElement).display,
  window.getComputedStyle(video.parentElement).alignItems,
  window.getComputedStyle(video.parentElement).justifyContent
)
    })
  }, [cameraOn])

  if (!detectCanvasRef.current && typeof document !== 'undefined') {
    detectCanvasRef.current = document.createElement('canvas')
  }
  if (!fullCanvasRef.current && typeof document !== 'undefined') {
    fullCanvasRef.current = document.createElement('canvas')
  }
  if (!resultCanvasRef.current && typeof document !== 'undefined') {
    resultCanvasRef.current = document.createElement('canvas')
  }

  useEffect(() => {
    categoryRef.current = category
  }, [category])

  useEffect(() => {
    loadDeckData()
      .then(data => {
        if (data) {
          setDeckName(data.deckName || '')
          setCategory(data.category || categories[0])
          setCards(data.cards || [])
        }
        setDeckLoaded(true)
      })
      .catch(error => {
        console.error('データ読み込みエラー:', error)
        setDeckLoaded(true)
      })
  }, [])

  useEffect(() => {
    if (!deckLoaded) return

    saveDeckData({
      deckName,
      category,
      cards,
    }).catch(error => {
      console.error('自動保存エラー:', error)
    })
  }, [deckLoaded, deckName, category, cards])

  useEffect(() => {
    getOpenCV()
      .then(cv => {
        cvRef.current = cv
        setCvReady(true)
      })
      .catch(() => {
        setCameraError('画像処理ライブラリを読み込めませんでした。')
      })
  }, [])

  useEffect(() => {
    return () => {
      clearInterval(timerRef.current)
      clearTimeout(cooldownRef.current)
      streamRef.current?.getTracks().forEach(track => track.stop())
      audioContextRef.current?.close().catch(() => {})
    }
  }, [])

  function playShutterSound() {
    try {
      const audio = audioContextRef.current
      if (!audio || audio.state !== 'running') return

      const now = audio.currentTime

      // 「カシャッ」という短い機械音を、ノイズとクリック音で作る
      const duration = 0.12
      const bufferSize = Math.floor(audio.sampleRate * duration)
      const noiseBuffer = audio.createBuffer(1, bufferSize, audio.sampleRate)
      const noiseData = noiseBuffer.getChannelData(0)
      for (let i = 0; i < bufferSize; i++) {
        const fade = 1 - i / bufferSize
        noiseData[i] = (Math.random() * 2 - 1) * fade
      }

      const noise = audio.createBufferSource()
      noise.buffer = noiseBuffer

      const filter = audio.createBiquadFilter()
      filter.type = 'bandpass'
      filter.frequency.setValueAtTime(2100, now)
      filter.Q.setValueAtTime(0.8, now)

      const noiseGain = audio.createGain()
      noiseGain.gain.setValueAtTime(0.0001, now)
      noiseGain.gain.exponentialRampToValueAtTime(0.42, now + 0.008)
      noiseGain.gain.exponentialRampToValueAtTime(0.0001, now + duration)

      noise.connect(filter)
      filter.connect(noiseGain)
      noiseGain.connect(audio.destination)
      noise.start(now)
      noise.stop(now + duration)

      // シャッターの「カチッ」という先頭のクリック
      const click = audio.createOscillator()
      const clickGain = audio.createGain()
      click.type = 'square'
      click.frequency.setValueAtTime(950, now)
      click.frequency.exponentialRampToValueAtTime(180, now + 0.035)
      clickGain.gain.setValueAtTime(0.22, now)
      clickGain.gain.exponentialRampToValueAtTime(0.0001, now + 0.04)
      click.connect(clickGain)
      clickGain.connect(audio.destination)
      click.start(now)
      click.stop(now + 0.04)
    } catch (error) {
      console.warn('シャッター音を再生できませんでした:', error)
    }
  }

  function addCapturedCard(imageUrl) {
    setCards(previous => [
      ...previous,
      {
        id: Date.now() + Math.random(),
        name: `スキャンカード ${previous.length + 1}`,
        imageUrl,
        category: categoryRef.current,
        count: 1,
      },
    ])

    // 先にフラッシュ表示を要求し、次の描画タイミングで音を鳴らす
    setFlash(true)
    requestAnimationFrame(() => playShutterSound())
    setTimeout(() => setFlash(false), 180)
  }

  async function startCamera() {
    setCameraError('')

    if (!cvRef.current) {
      setCameraError('画像処理ライブラリを準備しています。少し待ってください。')
      return
    }

    try {
      // カメラ起動ボタンを押したタイミングで音声を初期化（ブラウザの再生制限に対応）
      const AudioContextClass =
        window.AudioContext || window.webkitAudioContext

      if (AudioContextClass) {
        try {
          if (!audioContextRef.current) {
            audioContextRef.current = new AudioContextClass()
          }
          if (audioContextRef.current.state === 'suspended') {
            await audioContextRef.current.resume()
          }
        } catch (audioError) {
          console.warn('音声を初期化できませんでした:', audioError)
        }
      }

      const stream = await navigator.mediaDevices.getUserMedia({
video: {
  facingMode: { ideal: 'environment' },
  width: { ideal: 1920 },
  height: { ideal: 1080 },
},
audio: false,
})

      streamRef.current = stream

      // 起動ごとに video 要素を新しく作り直してからストリームを接続する
      const video = await new Promise(resolve => {
        videoElementReadyRef.current = resolve
        setVideoElementKey(previousKey => previousKey + 1)
      })

      video.srcObject = stream

if (video.readyState < 1) {
  await new Promise(resolve => {
    video.addEventListener('loadedmetadata', resolve, { once: true })
  })
}

      await trySetZoom(stream, TARGET_ZOOM)

      await video.play()

      console.log('映像サイズ:', video.videoWidth, video.videoHeight)
      console.log('カメラ設定:', stream.getVideoTracks()[0].getSettings())

      setCameraOn(true)
      setScanStatus('緑枠の中にカードを置いてください')

      lockedRef.current = false
      stableRef.current = null

      timerRef.current = setInterval(scanFrame, 50)
    } catch {
      setCameraError('カメラを起動できませんでした。許可設定を確認してください。')
    }
  }
  

  function scanFrame() {
    const video = videoRef.current
    const cv = cvRef.current

    if (!video || !cv || !video.videoWidth) return

    try {
      const state = measureGuideArea(
        cv,
        video,
        detectCanvasRef.current,
        baselineLumaRef.current
      )
      const overlay = overlayRef.current

      if (overlay) {
        const width = DETECT_WIDTH
        const height = Math.round(
          (video.videoHeight * width) / video.videoWidth
        )
        overlay.width = width
        overlay.height = height

        const ctx = overlay.getContext('2d')
        ctx.clearRect(0, 0, width, height)

        const { x, y, width: gw, height: gh } = state.rect

        ctx.save()

        // ガイド枠内の3×3補助グリッド線
        ctx.strokeStyle = 'rgba(0, 255, 0, 0.35)'
        ctx.lineWidth = 1.5
        ctx.setLineDash([])

        for (let i = 1; i <= 2; i++) {
          const vx = x + (gw * i) / 3
          ctx.beginPath()
          ctx.moveTo(vx, y)
          ctx.lineTo(vx, y + gh)
          ctx.stroke()

          const hy = y + (gh * i) / 3
          ctx.beginPath()
          ctx.moveTo(x, hy)
          ctx.lineTo(x + gw, hy)
          ctx.stroke()
        }

        // MTGサイズ（63:88）の緑枠を最初から表示
        ctx.strokeStyle = '#00ff00'
        ctx.lineWidth = state.hasCard ? 6 : 4
        ctx.setLineDash([])
        ctx.strokeRect(x, y, gw, gh)

        ctx.restore()
      }

      if (!state.hasCard) {
  if (state.edgeRatio < MIN_EDGE_RATIO * 0.6) {
    baselineLumaRef.current =
      baselineLumaRef.current == null
        ? state.meanLuma
        : baselineLumaRef.current * 0.8 + state.meanLuma * 0.2
  }

  stableRef.current = null

  if (lockedRef.current) {
    if (removedSinceRef.current == null) {
      removedSinceRef.current = Date.now()
    }

    if (Date.now() - removedSinceRef.current >= 80) {
      lockedRef.current = false
      removedSinceRef.current = null
      setScanStatus('カードを取り除きました。次のカードを置いてください')
    }
  } else {
    removedSinceRef.current = null
    setScanStatus('緑枠の中にカードを置いてください')
  }

  return
}

      if (lockedRef.current) return

      const now = Date.now()
      const previous = stableRef.current

      if (!previous) {
        stableRef.current = {
          edgeRatio: state.edgeRatio,
          meanLuma: state.meanLuma,
          since: now,
        }
        setScanStatus('カードを検知しました。静止すると自動撮影します')
        return
      }

      const edgeDiff = Math.abs(state.edgeRatio - previous.edgeRatio)
      const lumaDiff = Math.abs(state.meanLuma - previous.meanLuma)

      if (edgeDiff < MAX_EDGE_DIFF && lumaDiff < MAX_LUMA_DIFF) {
        if (now - previous.since >= STABLE_MS) {
          lockedRef.current = true
          stableRef.current = null

          const image = cropGuideCard(
            video,
            fullCanvasRef.current,
            resultCanvasRef.current
          )
          addCapturedCard(image)

          setScanStatus('撮影しました。カードを取り除いてください')

        }
      } else {
        stableRef.current = {
          edgeRatio: state.edgeRatio,
          meanLuma: state.meanLuma,
          since: now,
        }
      }
    } catch (error) {
      console.error(error)
    }
  }

  function stopCamera() {
    clearInterval(timerRef.current)
    clearTimeout(cooldownRef.current)

    streamRef.current?.getTracks().forEach(track => track.stop())
    streamRef.current = null

    if (videoRef.current) {
  videoRef.current.pause()
  videoRef.current.srcObject = null
}

    setCameraOn(false)
    setScanStatus('カメラ停止中')
    lockedRef.current = false
    stableRef.current = null
    baselineLumaRef.current = null
    removedSinceRef.current = null
  }

  async function addCard(event) {
    const file = event.target.files?.[0]
    if (!file) return

    const imageUrl = await new Promise((resolve, reject) => {
      const reader = new FileReader()
      reader.onload = () => resolve(reader.result)
      reader.onerror = reject
      reader.readAsDataURL(file)
    })

    const name = file.name.replace(/\.[^/.]+$/, '')

    setCards(previous => [
      ...previous,
      {
        id: Date.now() + Math.random(),
        name,
        imageUrl,
        category,
        count: 1,
      },
    ])

    event.target.value = ''
  }

  function moveCard(draggedId, targetId) {
  setCards(previous => {
    const draggedIndex = previous.findIndex(card => card.id === draggedId)
    const targetIndex = previous.findIndex(card => card.id === targetId)

    if (draggedIndex === -1 || targetIndex === -1) return previous

    const updated = [...previous]
    const [draggedCard] = updated.splice(draggedIndex, 1)
    updated.splice(targetIndex, 0, draggedCard)

    return updated
  })
}

  function deleteCard(id) {
    setCards(previous => {
      const target = previous.find(card => card.id === id)

      if (target?.imageUrl.startsWith('blob:')) {
        URL.revokeObjectURL(target.imageUrl)
      }

      return previous.filter(card => card.id !== id)
    })
  }

  function changeCardCount(id, delta) {
    setCards(previous =>
      previous.map(card =>
        card.id === id
          ? {
              ...card,
              count: Math.max(1, (Number(card.count) || 1) + delta),
            }
          : card
      )
    )
  }

  const mainCards = cards.filter(card => card.category !== 'サイドボード')
  const sideCards = cards.filter(card => card.category === 'サイドボード')
  const mainCardCount = mainCards.reduce(
    (total, card) => total + (Number(card.count) || 1),
    0
  )
  const sideCardCount = sideCards.reduce(
    (total, card) => total + (Number(card.count) || 1),
    0
  )
  const pngCategories = categories
    .map(name => ({
      name,
      cards: cards.filter(card => card.category === name),
    }))
    .filter(item => item.cards.length > 0)


const downloadVerticalPng = async () => {
  const canvas = document.createElement('canvas')
  const ctx = canvas.getContext('2d')

const padding = 120
const cardWidth = 234
const width = 6 * cardWidth + padding * 2
  const cardHeight = (cardWidth * 88) / 63
  const gap = 0
  const columns = 6

  const gold = '#D6B15C'
  const darkGold = '#8F6B2E'

  const loadImage = src => {
    return new Promise((resolve, reject) => {
      const img = new Image()
      img.onload = () => resolve(img)
      img.onerror = reject
      img.src = src
    })
  }

  try {
    const loadedCategories = []

   for (const item of pngCategories) {
  const loadedCards = []

  for (const card of item.cards) {
    const img = await loadImage(card.imageUrl)
    const count = Math.max(1, Number(card.count) || 1)

    loadedCards.push({
      image: img,
      count: count,
    })
  }

  loadedCategories.push({
    name: item.name,
    cards: loadedCards,
    total: loadedCards.reduce((sum, card) => sum + card.count, 0),
  })
}

    let totalHeight = padding + 140

    for (const item of loadedCategories) {
      const rows = Math.ceil(item.cards.length / columns)
      totalHeight += 80 + rows * (cardHeight + gap) + 35
    }

    totalHeight += padding

    canvas.width = width
    canvas.height = totalHeight

    // 黒背景
    ctx.fillStyle = '#111111'
    ctx.fillRect(0, 0, width, totalHeight)

    let y = padding

    // デッキ名
    ctx.fillStyle = gold
    ctx.font = 'bold 58px sans-serif'
    ctx.fillText(deckName || 'デッキリスト', padding, y + 55)

    // タイトル下のゴールドライン
ctx.fillStyle = darkGold
const gridWidth = columns * cardWidth + (columns - 1) * gap
ctx.fillRect(padding, y + 85, gridWidth, 3)

    y += 140

    for (const item of loadedCategories) {
      // カテゴリ見出し
ctx.fillStyle = '#252119'
const gridWidth = columns * cardWidth + (columns - 1) * gap
ctx.fillRect(padding, y, gridWidth, 60)

      // 左側のゴールドライン
      ctx.fillStyle = gold
      ctx.fillRect(padding, y, 6, 60)

      // カテゴリ名
      ctx.fillStyle = gold
      ctx.font = 'bold 30px sans-serif'
      ctx.fillText(
       `${item.name}  ${item.total}枚`,
        padding + 22,
        y + 41
      )

      y += 80

     // カード画像と枚数表示
for (let i = 0; i < item.cards.length; i++) {
  const col = i % columns
  const row = Math.floor(i / columns)

  const x = padding + col * (cardWidth + gap)
  const cardY = y + row * (cardHeight + gap)

  const card = item.cards[i]

  ctx.drawImage(card.image, x, cardY, cardWidth, cardHeight)

  // 枚数バッジ
  const badgeWidth = Math.max(90, cardWidth * 0.34)
  const badgeHeight = Math.max(48, cardHeight * 0.085)
  const badgeBottomGap = 18

  ctx.fillStyle = 'rgba(0, 0, 0, 0.78)'
  ctx.fillRect(
    x,
    cardY + cardHeight - badgeHeight - badgeBottomGap,
    badgeWidth,
    badgeHeight
  )

  ctx.fillStyle = '#FFFFFF'
  ctx.font = `bold ${Math.max(36, cardWidth * 0.19)}px sans-serif`
  ctx.textAlign = 'left'
  ctx.textBaseline = 'middle'
  ctx.fillText(
    `×${card.count}`,
    x + badgeWidth * 0.12,
    cardY + cardHeight - badgeHeight / 2 - badgeBottomGap
  )

  ctx.textBaseline = 'alphabetic'
}

const rows = Math.ceil(item.cards.length / columns)
y += rows * (cardHeight + gap) + 35
    }

    const dataUrl = canvas.toDataURL('image/jpeg', 0.95)

    const response = await fetch(dataUrl)
    const blob = await response.blob()

    const file = new File(
      [blob],
      `${deckName || 'デッキリスト'}_縦長.jpg`,
      { type: 'image/jpeg' }
    )

    if (navigator.canShare && navigator.canShare({ files: [file] })) {
      await navigator.share({
        files: [file],
        title: 'デッキリスト',
      })
    } else {
      const link = document.createElement('a')
      link.download = file.name
      link.href = dataUrl
      link.click()
    }
  } catch (error) {
    console.error(error)
    alert('画像の作成に失敗しました。')
  }
}

const downloadLandscapePng = async () => {
  const canvas = document.createElement('canvas')
  const ctx = canvas.getContext('2d')

  const width = 3840
  const height = 2160
  const padding = 110
  const ratio = 88 / 63
  const gap = 8

  const gold = '#D6B15C'
  const barColor = '#252119'

  const loadImage = src => {
    return new Promise((resolve, reject) => {
      const img = new Image()
      img.onload = () => resolve(img)
      img.onerror = reject
      img.src = src
    })
  }

  try {
    // カードは重複させず、登録された1種類につき画像1枚
    const mainCards = pngCategories
      .filter(item => item.name !== 'サイドボード')
      .flatMap(item => item.cards)
      .filter(card => card.imageUrl)

    const sideCards = pngCategories
      .filter(item => item.name === 'サイドボード')
      .flatMap(item => item.cards)
      .filter(card => card.imageUrl)

    const loadCards = async cardList => {
      const result = []

      for (const card of cardList) {
        result.push({
          image: await loadImage(card.imageUrl),
          count: Math.max(1, Number(card.count) || 1),
        })
      }

      return result
    }

    const mainImages = await loadCards(mainCards)
    const sideImages = await loadCards(sideCards)

    const mainTotal = mainImages.reduce(
      (sum, card) => sum + card.count,
      0
    )

    const sideTotal = sideImages.reduce(
      (sum, card) => sum + card.count,
      0
    )

    canvas.width = width
    canvas.height = height

    // 黒背景
    ctx.fillStyle = '#111111'
    ctx.fillRect(0, 0, width, height)

    
    // 見出しとカード配置
    const headerHeight = 60
    const sectionGap = 35
    const columns = 8

    const mainRows = Math.ceil(mainImages.length / columns)
    const sideRows = Math.ceil(sideImages.length / columns)

    const sectionCount =
      (mainImages.length > 0 ? 1 : 0) +
      (sideImages.length > 0 ? 1 : 0)

    const totalRows = mainRows + sideRows
    const availableWidth = width - padding * 2

    const widthByScreen =
      (availableWidth - gap * (columns - 1)) / columns

    const availableHeight =
      height -
      padding * 2 -
      headerHeight * sectionCount -
      40 * sectionCount -
      sectionGap -
      gap * totalRows

    const cardWidth = totalRows > 0
      ? Math.min(
          widthByScreen,
          availableHeight / totalRows / ratio
        )
      : widthByScreen

    const cardHeight = cardWidth * ratio

    const gridWidth =
  columns * cardWidth + (columns - 1) * gap

const gridX = (width - gridWidth) / 2
const badgeBottomGap = 18

    // カード画像と枚数表示
    const drawCard = (card, x, y) => {
      ctx.drawImage(card.image, x, y, cardWidth, cardHeight)

const badgeWidth = Math.max(90, cardWidth * 0.34)
const badgeHeight = Math.max(48, cardHeight * 0.085)

ctx.fillStyle = 'rgba(0, 0, 0, 0.78)'
ctx.fillRect(
  x,
  y + cardHeight - badgeHeight - badgeBottomGap,
  badgeWidth,
  badgeHeight
)

ctx.fillStyle = '#FFFFFF'
ctx.font = `bold ${Math.max(36, cardWidth * 0.19)}px sans-serif`
ctx.textAlign = 'left'
ctx.textBaseline = 'middle'
ctx.fillText(
  `×${card.count}`,
  x + badgeWidth * 0.12,
  y + cardHeight - badgeHeight / 2 - badgeBottomGap
)

      ctx.textBaseline = 'alphabetic'
    }

    // 見出し
    const drawHeader = (title, count, y) => {
      ctx.fillStyle = barColor
      ctx.fillRect(gridX, y, gridWidth, headerHeight)

      ctx.fillStyle = gold
      ctx.fillRect(gridX, y, 6, headerHeight)

      ctx.fillStyle = gold
      ctx.font = 'bold 32px sans-serif'
      ctx.textAlign = 'left'
      ctx.fillText(
        `${title} (${count})`,
        gridX + 22,
        y + 41
      )
    }

    let currentY = padding

    // メインボード（上段・9列）
    if (mainImages.length > 0) {
      drawHeader('メインボード', mainTotal, currentY)
      currentY += headerHeight + 20

      mainImages.forEach((card, i) => {
        const col = i % columns
        const row = Math.floor(i / columns)

        const x = gridX + col * (cardWidth + gap)
        const y = currentY + row * (cardHeight + gap)

        drawCard(card, x, y)
      })

      currentY += mainRows * (cardHeight + gap) + sectionGap
    }

    // サイドボード（下段・9列）
    if (sideImages.length > 0) {
      drawHeader('サイドボード', sideTotal, currentY)
      currentY += headerHeight + 20

      sideImages.forEach((card, i) => {
        const col = i % columns
        const row = Math.floor(i / columns)

        const x = gridX + col * (cardWidth + gap)
        const y = currentY + row * (cardHeight + gap)

        drawCard(card, x, y)
      })
    }

    // PNG保存
    const dataUrl = canvas.toDataURL('image/png')
    const response = await fetch(dataUrl)
    const blob = await response.blob()

    const file = new File(
      [blob],
      `${deckName || 'デッキリスト'}_横長.png`,
      { type: 'image/png' }
    )

    if (navigator.canShare && navigator.canShare({ files: [file] })) {
      await navigator.share({
        files: [file],
        title: 'デッキリスト',
      })
    } else {
      const link = document.createElement('a')
      link.download = file.name
      link.href = dataUrl
      link.click()
    }
  } catch (error) {
    console.error(error)
    alert('画像の作成に失敗しました。')
  }
}

    
  const clearAllCards = () => {
    const confirmed = window.confirm(
      'デッキ名と登録したカードをすべて削除しますか？'
    )

    if (!confirmed) return

    setDeckName('')
    setCategory(categories[0])
    setCards([])
  }

  return (
    <main className="app">
      <div id="deck-png-vertical" className="deck-png">
        <h1>{deckName || 'デッキリスト'}</h1>

        {pngCategories.map(item => (
          <section className="png-category" key={item.name}>
            <h2>{item.name}</h2>
            <div className="png-card-grid">
              {item.cards.map(card => (
                <img
                  key={card.id}
                  src={card.imageUrl}
                  alt={card.name}
                />
              ))}
            </div>
          </section>
        ))}
      </div>

      <div id="deck-png-landscape" className="deck-png-landscape">
        <h1>{deckName || 'デッキリスト'}</h1>

        {pngCategories.map(item => (
          <section className="landscape-category" key={item.name}>
            <h2>{item.name}</h2>
            <div className="landscape-card-grid">
              {item.cards.map(card => (
                <img
                  key={card.id}
                  src={card.imageUrl}
                  alt={card.name}
                />
              ))}
            </div>
          </section>
        ))}
      </div>

      <header className="header">
        <div className="eyebrow">MAGIC: THE GATHERING</div>
        <h1>DECK LIST MAKER</h1>
        <p>リアルカードでデッキリストを作成</p>
      </header>

      <section className="deck-panel">
        <label>デッキ名</label>
        <input
          value={deckName}
          onChange={event => setDeckName(event.target.value)}
          placeholder="デッキ名を入力してください"
        />
      </section>

      <section className="deck-panel">
        <div className="section-title">
          <h2>MAIN DECK</h2>
          <span>{mainCardCount} 枚</span>
        </div>

        <div className="category-list">
          {categories.slice(0, 5).map(item => (
            <button
              key={item}
              className={category === item ? 'category active' : 'category'}
              onClick={() => setCategory(item)}
            >
              {item}
            </button>
          ))}
        </div>

        <CardList
  cards={cards.filter(card => card.category === category)}
  onDelete={deleteCard}
  onMove={moveCard}
  onChangeCount={changeCardCount}
/>
      </section>

      <section className="deck-panel">
        <div className="section-title">
          <h2>SIDEBOARD</h2>
          <span>{sideCardCount} 枚</span>
        </div>

        <button
          className={category === 'サイドボード' ? 'category active' : 'category'}
          onClick={() => setCategory('サイドボード')}
        >
          サイドボードを選択
        </button>

        <CardList
  cards={sideCards}
  onDelete={deleteCard}
  onMove={moveCard}
  onChangeCount={changeCardCount}
/>
      </section>

      <section
        className={
          cameraOn ? 'deck-panel camera-panel scanning' : 'deck-panel camera-panel'
        }
      >
        <div className="section-title">
          <h2>CARD SCANNER</h2>
          <span>{category}</span>
        </div>

        <div className="camera-screen">
          <video
            key={videoElementKey}
            ref={videoRef}
            autoPlay
            muted
            playsInline
            className={cameraOn ? 'camera-video visible' : 'camera-video'}
          />
          <canvas ref={overlayRef} className="camera-overlay" />
          {flash && <div className="camera-flash" />}

          {!cameraOn && <p>カメラは停止中です</p>}
        </div>

        <p className="scan-status">{scanStatus}</p>

        {cameraError && <p className="camera-error">{cameraError}</p>}

        {!cameraOn ? (
          <button
            className="add-button"
            onClick={startCamera}
            disabled={!cvReady}
          >
            {!cvReady ? '画像処理を準備中...' : 'カメラを起動'}
          </button>
        ) : (
          <button className="stop-button" onClick={stopCamera}>
            カメラを停止
          </button>
        )}
      </section>

      <input
        ref={fileInputRef}
        type="file"
        accept="image/*"
        onChange={addCard}
        style={{ display: 'none' }}
      />

      <button
        className="add-button"
        onClick={() => fileInputRef.current?.click()}
      >
        ＋ カード画像を追加
      </button>

      <div className="png-export-area">
        <h2>デッキリストの出力</h2>
        <p>保存する画像の形式を選択してください。</p>

        <div className="export-button-row">
          <button
            className="add-button export-button-social"
            onClick={downloadVerticalPng}
          >
            SNS用を保存
          </button>

          <button
            className="add-button export-button-pc"
            onClick={downloadLandscapePng}
          >
            PC用を保存
          </button>
        </div>
      </div>

      <button className="add-button" onClick={clearAllCards}>
        すべてクリア
      </button>
    </main>
  )
}

let touchDraggedCardId = null
let touchDropTargetId = null

function CardList({ cards, onDelete, onMove, onChangeCount }) {
  if (cards.length === 0) {
    return <p className="empty">まだカードが登録されていません</p>
  }

  return (
    <div className="card-list">
      {cards.map(card => (
        <div
          className="card-row"
          key={card.id}
          data-card-id={card.id}
          draggable
          onDragStart={e => {
            e.dataTransfer.setData("text/plain", String(card.id))
            e.currentTarget.classList.add("dragging")
          }}
          onDragEnd={e => {
            e.currentTarget.classList.remove("dragging")
            document.querySelectorAll(".drag-over").forEach(el =>
              el.classList.remove("drag-over")
            )
          }}
          onDragOver={e => {
            e.preventDefault()
            e.currentTarget.classList.add("drag-over")
          }}
          onDragLeave={e => {
            e.currentTarget.classList.remove("drag-over")
          }}
          onDrop={e => {
            e.preventDefault()
            const draggedId = Number(
              e.dataTransfer.getData("text/plain")
            )
            onMove(draggedId, card.id)
            document.querySelectorAll(".drag-over").forEach(el =>
              el.classList.remove("drag-over")
            )
          }}
        >
          <img
            className="card-image"
            src={card.imageUrl}
            alt={card.name}
            onPointerDown={e => {
              if (e.pointerType !== "touch") return

              touchDraggedCardId = card.id
              touchDropTargetId = card.id
              e.currentTarget.closest(".card-row").classList.add("dragging")
              e.currentTarget.setPointerCapture(e.pointerId)
            }}
            onPointerMove={e => {
              if (touchDraggedCardId === null) return

              const target = document
                .elementFromPoint(e.clientX, e.clientY)
                ?.closest(".card-row")

              document.querySelectorAll(".drag-over").forEach(el =>
                el.classList.remove("drag-over")
              )

              if (target) {
                touchDropTargetId = Number(target.dataset.cardId)
                target.classList.add("drag-over")
              }
            }}
            onPointerUp={e => {
              if (touchDraggedCardId === null) return

              const fromId = touchDraggedCardId
              const toId = touchDropTargetId

              document.querySelectorAll(".dragging, .drag-over").forEach(el => {
                el.classList.remove("dragging", "drag-over")
              })

              touchDraggedCardId = null
              touchDropTargetId = null

              if (fromId !== toId && toId !== null) {
                onMove(fromId, toId)
              }
            }}
            onPointerCancel={() => {
              touchDraggedCardId = null
              touchDropTargetId = null
              document.querySelectorAll(".dragging, .drag-over").forEach(el => {
                el.classList.remove("dragging", "drag-over")
              })
            }}
          />
<div className="card-info">
  <div className="card-info-main">
    <span className="card-name" title={card.name}>{card.name}</span>
    <div className="quantity-control">
      <button
        className="quantity-button"
        onClick={() => onChangeCount(card.id, -1)}
        aria-label="枚数を減らす"
      >
        −
      </button>
      <span className="quantity-value">{Number(card.count) || 1}</span>
      <button
        className="quantity-button"
        onClick={() => onChangeCount(card.id, 1)}
        aria-label="枚数を増やす"
      >
        ＋
      </button>
    </div>
  </div>
  <button className="delete-button" onClick={() => onDelete(card.id)}>
    削除
  </button>
</div>
        </div>
      ))}
    </div>
  )
}


export default App
