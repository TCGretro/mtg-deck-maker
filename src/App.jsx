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
const TARGET_ZOOM = 1.5

// ガイド枠の最大占有率（画面幅・高さの何割まで使うか）と MTGカード比率 (63:88)
const GUIDE_MAX_WIDTH_RATIO = 0.65
const GUIDE_MAX_HEIGHT_RATIO = 0.80
const CARD_ASPECT = 63 / 88 // 幅 / 高さ

// ガイド枠内にカードが置かれたとみなすエッジ画素の割合しきい値
const MIN_EDGE_RATIO = 0.035
// 静止判定の許容変化量
const MAX_EDGE_DIFF = 0.025
const MAX_LUMA_DIFF = 8
// 静止とみなす継続時間（ms）と撮影後のクールタイム（ms）
const STABLE_MS = 300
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

  // 幅基準と高さ基準の小さい方を採用して、縦持ち・横持ちどちらでも確実に枠内に収める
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

function measureGuideArea(cv, video, workCanvas) {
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

    return {
      rect,
      edgeRatio,
      meanLuma,
      hasCard: edgeRatio >= MIN_EDGE_RATIO,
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
  const [cardInGuide, setCardInGuide] = useState(false)

  const fileInputRef = useRef(null)
  const videoRef = useRef(null)
  const overlayRef = useRef(null)
  const streamRef = useRef(null)
  const timerRef = useRef(null)
  const cooldownRef = useRef(null)
  const stableRef = useRef(null)
  const lockedRef = useRef(false)
  const cvRef = useRef(null)
  const categoryRef = useRef(category)

  const detectCanvasRef = useRef(null)
  const fullCanvasRef = useRef(null)
  const resultCanvasRef = useRef(null)

  if (!detectCanvas
