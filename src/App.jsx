import { useEffect, useRef, useState } from 'react'
import cvModule from '@techstark/opencv-js'
import { toJpeg, toPng } from 'html-to-image'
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

function orderPoints(points) {
  const sums = points.map(p => p.x + p.y)
  const diffs = points.map(p => p.y - p.x)

  return [
    points[sums.indexOf(Math.min(...sums))],
    points[diffs.indexOf(Math.min(...diffs))],
    points[sums.indexOf(Math.max(...sums))],
    points[diffs.indexOf(Math.max(...diffs))],
  ]
}

function detectCard(cv, video) {
  const width = 640
  const height = Math.round(video.videoHeight * width / video.videoWidth)

  const source = new cv.Mat(height, width, cv.CV_8UC4)
  const gray = new cv.Mat()
  const blurred = new cv.Mat()
  const edges = new cv.Mat()
  const contours = new cv.MatVector()
  const hierarchy = new cv.Mat()

  try {
    const canvas = document.createElement('canvas')
    canvas.width = width
    canvas.height = height

    const context = canvas.getContext('2d')
    context.drawImage(video, 0, 0, width, height)

    const image = context.getImageData(0, 0, width, height)
    source.data.set(image.data)

    cv.cvtColor(source, gray, cv.COLOR_RGBA2GRAY)
    cv.GaussianBlur(gray, blurred, new cv.Size(5, 5), 0)
    cv.Canny(blurred, edges, 60, 160)

    cv.findContours(
      edges,
      contours,
      hierarchy,
      cv.RETR_EXTERNAL,
      cv.CHAIN_APPROX_SIMPLE
    )

    let best = null
    let bestArea = 0

    for (let i = 0; i < contours.size(); i++) {
      const contour = contours.get(i)
      const perimeter = cv.arcLength(contour, true)
      const approx = new cv.Mat()

      cv.approxPolyDP(contour, approx, 0.025 * perimeter, true)

      if (approx.rows === 4 && cv.isContourConvex(approx)) {
        const area = Math.abs(cv.contourArea(approx))
        const rect = cv.boundingRect(approx)
        const ratio = Math.min(rect.width, rect.height) /
          Math.max(rect.width, rect.height)

        if (
          area > bestArea &&
          area > width * height * 0.08 &&
          ratio > 0.62 &&
          ratio < 0.80
        ) {
          bestArea = area

          const points = []
          for (let j = 0; j < 4; j++) {
            points.push({
              x: approx.data32S[j * 2],
              y: approx.data32S[j * 2 + 1],
            })
          }

          best = orderPoints(points)
        }
      }

      approx.delete()
      contour.delete()
    }

    if (!best) return null

    return {
      points: best,
      area: bestArea,
      centerX: best.reduce((sum, p) => sum + p.x, 0) / 4,
      centerY: best.reduce((sum, p) => sum + p.y, 0) / 4,
    }
  } finally {
    source.delete()
    gray.delete()
    blurred.delete()
    edges.delete()
    contours.delete()
    hierarchy.delete()
  }
}

function cropCard(cv, video, points) {
  const scaleX = video.videoWidth / 640
  const scaleY = video.videoHeight / Math.round(
    video.videoHeight * 640 / video.videoWidth
  )

  const source = new cv.Mat(
    video.videoHeight,
    video.videoWidth,
    cv.CV_8UC4
  )

  const canvas = document.createElement('canvas')
  canvas.width = video.videoWidth
  canvas.height = video.videoHeight

  const context = canvas.getContext('2d')
  context.drawImage(video, 0, 0)

  source.data.set(
    context.getImageData(0, 0, canvas.width, canvas.height).data
  )

  const srcPoints = orderPoints(points).map(p => ({
    x: p.x * scaleX,
    y: p.y * scaleY,
  }))

  const src = cv.matFromArray(4, 1, cv.CV_32FC2, [
    srcPoints[0].x, srcPoints[0].y,
    srcPoints[1].x, srcPoints[1].y,
    srcPoints[2].x, srcPoints[2].y,
    srcPoints[3].x, srcPoints[3].y,
  ])

  const dst = cv.matFromArray(4, 1, cv.CV_32FC2, [
    0, 0,
    CARD_WIDTH - 1, 0,
    CARD_WIDTH - 1, CARD_HEIGHT - 1,
    0, CARD_HEIGHT - 1,
  ])

  const transform = cv.getPerspectiveTransform(src, dst)
  const output = new cv.Mat()

  try {
    cv.warpPerspective(
      source,
      output,
      transform,
      new cv.Size(CARD_WIDTH, CARD_HEIGHT)
    )

    const resultCanvas = document.createElement('canvas')
    resultCanvas.width = CARD_WIDTH
    resultCanvas.height = CARD_HEIGHT

    cv.imshow(resultCanvas, output)

    return resultCanvas.toDataURL('image/jpeg', 0.96)
  } finally {
    source.delete()
    src.delete()
    dst.delete()
    transform.delete()
    output.delete()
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

  const fileInputRef = useRef(null)
  const videoRef = useRef(null)
  const overlayRef = useRef(null)
  const streamRef = useRef(null)
  const timerRef = useRef(null)
  const stableRef = useRef(null)
  const lockedRef = useRef(false)
  const cvRef = useRef(null)
  const categoryRef = useRef(category)
  const cardsRef = useRef(cards)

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
    cardsRef.current = cards
  }, [cards])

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
      streamRef.current?.getTracks().forEach(track => track.stop())
    }
  }, [])

  function addCapturedCard(imageUrl)  {
  setCards(previous => [
    ...previous,
    {
      id: Date.now() + Math.random(),
      name: `スキャンカード ${previous.length + 1}`,
      imageUrl,
      category: categoryRef.current,
    },
  ])

  setFlash(true)
  setTimeout(() => setFlash(false), 180)
}

  async function startCamera() {
    setCameraError('')

    if (!cvRef.current) {
      setCameraError('画像処理ライブラリを準備しています。少し待ってください。')
      return
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: { ideal: 'environment' },
          width: { ideal: 1920 },
          height: { ideal: 1080 },
        },
        audio: false,
      })

      streamRef.current = stream
      videoRef.current.srcObject = stream

      await videoRef.current.play()

      setCameraOn(true)
      setScanStatus('カードをカメラに入れてください')

      lockedRef.current = false
      stableRef.current = null

      timerRef.current = setInterval(scanFrame, 250)
    } catch {
      setCameraError('カメラを起動できませんでした。許可設定を確認してください。')
    }
  }

  function scanFrame() {
    const video = videoRef.current
    const cv = cvRef.current

    if (!video || !cv || !video.videoWidth) return

    try {
      const detected = detectCard(cv, video)
            // 検出したカードの四隅を表示
      const overlay = overlayRef.current

      if (overlay) {
        const width = 640
        const height = Math.round(
          video.videoHeight * width / video.videoWidth
        )

        overlay.width = width
        overlay.height = height

        const ctx = overlay.getContext('2d')
        ctx.clearRect(0, 0, width, height)

        if (detected) {
          ctx.beginPath()
          ctx.moveTo(detected.points[0].x, detected.points[0].y)

          for (let i = 1; i < 4; i++) {
            ctx.lineTo(detected.points[i].x, detected.points[i].y)
          }

          ctx.closePath()
          ctx.strokeStyle = '#00ff00'
          ctx.lineWidth = 4
          ctx.stroke()

          ctx.fillStyle = '#ff0000'

          detected.points.forEach(point => {
            ctx.beginPath()
            ctx.arc(point.x, point.y, 7, 0, Math.PI * 2)
            ctx.fill()
          })
        }
      }

      if (!detected) {
        stableRef.current = null

        if (lockedRef.current) {
          if (!stableRef.current) {
            lockedRef.current = false
            setScanStatus('次のカードを待っています')
          }
        } else {
          setScanStatus('カードをカメラに入れてください')
        }

        return
      }

      if (lockedRef.current) return

      const now = Date.now()
      const previous = stableRef.current

      if (!previous) {
        stableRef.current = {
          ...detected,
          since: now,
        }
        setScanStatus('カードを検出しました。静止してください')
        return
      }

      const movement =
        Math.abs(detected.centerX - previous.centerX) +
        Math.abs(detected.centerY - previous.centerY)

      const areaChange = Math.abs(detected.area - previous.area) /
        Math.max(previous.area, 1)

      if (movement < 5 && areaChange < 0.08) {
        if (now - previous.since > 400) {
          lockedRef.current = true

          const image = cropCard(cv, video, detected.points)
          addCapturedCard(image)

          setScanStatus('撮影しました。カードを抜いてください')
        }
      } else {
        stableRef.current = {
          ...detected,
          since: now,
        }
      }
    } catch (error) {
      console.error(error)
    }
  }

  function stopCamera() {
    clearInterval(timerRef.current)

    streamRef.current?.getTracks().forEach(track => track.stop())
    streamRef.current = null

    if (videoRef.current) videoRef.current.srcObject = null

    setCameraOn(false)
    setScanStatus('カメラ停止中')
    lockedRef.current = false
    stableRef.current = null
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
      },
    ])

    event.target.value = ''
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

  const mainCards = cards.filter(card => card.category !== 'サイドボード')
  const sideCards = cards.filter(card => card.category === 'サイドボード')
    const pngCategories = categories.map(name => ({
    name,
    cards: cards.filter(card => card.category === name),
  })).filter(item => item.cards.length > 0)
   const downloadVerticalPng = async () => {
  const canvas = document.createElement('canvas')
  const ctx = canvas.getContext('2d')

  const width = 1200
  const padding = 60
  const cardWidth = 117
  const cardHeight = cardWidth * 88 / 63
  const gap = 20
  const columns = 8

  const loadImage = (src) => {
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
        loadedCards.push(img)
      }

      loadedCategories.push({
        name: item.name,
        images: loadedCards,
      })
    }

    let totalHeight = padding + 100

    for (const item of loadedCategories) {
      const rows = Math.ceil(item.images.length / columns)
      totalHeight += 65 + rows * (cardHeight + gap) + 35
    }

    totalHeight += padding

    canvas.width = width
    canvas.height = totalHeight

    ctx.fillStyle = '#ffffff'
    ctx.fillRect(0, 0, width, totalHeight)

    let y = padding

    ctx.fillStyle = '#222222'
    ctx.font = 'bold 48px sans-serif'
    ctx.fillText(deckName || 'デッキリスト', padding, y + 50)

    y += 100

    for (const item of loadedCategories) {
      ctx.fillStyle = '#e5e5e5'
      ctx.fillRect(padding, y, width - padding * 2, 55)

      ctx.fillStyle = '#222222'
      ctx.font = 'bold 28px sans-serif'
      ctx.fillText(`${item.name}　${item.images.length}枚`, padding + 15, y + 38)

      y += 75

      for (let i = 0; i < item.images.length; i++) {
        const col = i % columns
        const row = Math.floor(i / columns)

        const x = padding + col * (cardWidth + gap)
        const cardY = y + row * (cardHeight + gap)

        ctx.drawImage(
          item.images[i],
          x,
          cardY,
          cardWidth,
          cardHeight
        )
      }

      const rows = Math.ceil(item.images.length / columns)
      y += rows * (cardHeight + gap) + 20
    }

    const dataUrl = canvas.toDataURL('image/jpeg', 0.95)

    const response = await fetch(dataUrl)
    const blob = await response.blob()

    const file = new File(
      [blob],
      `${deckName || 'デッキリスト'}_縦長.jpg`,
      { type: 'image/jpeg' }
    )

    if (
      navigator.canShare &&
      navigator.canShare({ files: [file] })
    ) {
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

  const width = 1920
  const height = 1080
  const padding = 40
  const gap = 12
  const ratio = 88 / 63

  const loadImage = (src) => {
    return new Promise((resolve, reject) => {
      const img = new Image()
      img.onload = () => resolve(img)
      img.onerror = reject
      img.src = src
    })
  }

  try {
    const allCards = cards.filter(card => card.imageUrl)

    const images = []

    for (const card of allCards) {
      const img = await loadImage(card.imageUrl)
      images.push(img)
    }

    canvas.width = width
    canvas.height = height

    ctx.fillStyle = '#ffffff'
    ctx.fillRect(0, 0, width, height)

    ctx.fillStyle = '#222222'
    ctx.font = 'bold 48px sans-serif'
    ctx.textAlign = 'center'
    ctx.fillText(deckName || 'デッキリスト', width / 2, 70)

    const totalCards = images.length

    if (totalCards > 0) {
      const availableWidth = width - padding * 2
      const availableHeight = height - 130 - padding

      let bestWidth = 0
      let bestColumns = 1

      for (let columns = 1; columns <= totalCards; columns++) {
        const rows = Math.ceil(totalCards / columns)

        const widthByScreen =
          (availableWidth - gap * (columns - 1)) / columns

        const heightByScreen =
          (availableHeight - gap * (rows - 1)) / rows / ratio

        const candidateWidth = Math.min(
          widthByScreen,
          heightByScreen
        )

        if (candidateWidth > bestWidth) {
          bestWidth = candidateWidth
          bestColumns = columns
        }
      }

      const cardWidth = bestWidth
      const cardHeight = cardWidth * ratio

      for (let i = 0; i < images.length; i++) {
        const row = Math.floor(i / bestColumns)
        const col = i % bestColumns

        const cardsInRow = Math.min(
          bestColumns,
          totalCards - row * bestColumns
        )

        const rowWidth =
          cardsInRow * cardWidth + (cardsInRow - 1) * gap

        const startX = (width - rowWidth) / 2

        const x = startX + col * (cardWidth + gap)
        const y = 110 + row * (cardHeight + gap)

        ctx.drawImage(
          images[i],
          x,
          y,
          cardWidth,
          cardHeight
        )
      }
    }

    const dataUrl = canvas.toDataURL('image/png')

    const response = await fetch(dataUrl)
    const blob = await response.blob()

    const file = new File(
      [blob],
      `${deckName || 'デッキリスト'}_横長.png`,
      { type: 'image/png' }
    )

    if (
      navigator.canShare &&
      navigator.canShare({ files: [file] })
    ) {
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
    if (error.name !== 'AbortError') {
      console.error(error)
      alert('横長PNG画像を作成できませんでした。')
    }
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
          <span>{mainCards.length} 枚</span>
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
        />
      </section>

      <section className="deck-panel">
        <div className="section-title">
          <h2>SIDEBOARD</h2>
          <span>{sideCards.length} 枚</span>
        </div>

        <button
          className={category === 'サイドボード' ? 'category active' : 'category'}
          onClick={() => setCategory('サイドボード')}
        >
          サイドボードを選択
        </button>

        <CardList cards={sideCards} onDelete={deleteCard} />
      </section>

      <section className={cameraOn
  ? 'deck-panel camera-panel scanning'
  : 'deck-panel camera-panel'}>
        <div className="section-title">
          <h2>CARD SCANNER</h2>
          <span>{category}</span>
        </div>

        <div className="camera-screen">
          <video
            ref={videoRef}
            autoPlay
            muted
            playsInline
            className={cameraOn ? 'camera-video visible' : 'camera-video'}
          />
          <canvas
  ref={overlayRef}
  className="camera-overlay"
/>
          {flash && <div className="camera-flash" />}

          {!cameraOn && <p>カメラは停止中です</p>}
        </div>

        <p className="scan-status">{scanStatus}</p>

        {cameraError && (
          <p className="camera-error">{cameraError}</p>
        )}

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
<button
  className="add-button"
  onClick={clearAllCards}
>
  すべてクリア
</button>
    </main>
  )
}

function CardList({ cards, onDelete }) {
  if (cards.length === 0) {
    return <p className="empty">まだカードが登録されていません</p>
  }

  return (
    <div className="card-list">
      {cards.map(card => (
        <div className="card-row" key={card.id}>
          <img className="card-image" src={card.imageUrl} alt={card.name} />
          <div className="card-info">
            <span title={card.name}>{card.name}</span>
            <button onClick={() => onDelete(card.id)}>削除</button>
          </div>
        </div>
      ))}
    </div>
  )
}

export default App
