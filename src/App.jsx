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
const HOLD_FRAMES = 3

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

function isCardLikeQuad(points) {
  const ordered = orderPoints(points) // [左上, 右上, 右下, 左下]
  const [tl, tr, br, bl] = ordered
  const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y)

  const top = dist(tl, tr)
  const bottom = dist(bl, br)
  const left = dist(tl, bl)
  const right = dist(tr, br)

  // 向かい合う辺の長さが極端に崩れるノイズを除外
  const horizDiff = Math.abs(top - bottom) / Math.max(top, bottom, 1)
  const vertDiff = Math.abs(left - right) / Math.max(left, right, 1)
  if (horizDiff > 0.4 || vertDiff > 0.4) return false

  const avgWidth = (top + bottom) / 2
  const avgHeight = (left + right) / 2
  if (avgWidth < 40 || avgHeight < 40) return false

  // MTGカード比率(約0.716)を1〜2重スリーブ込み・わずかな歪み込みで広めに判定
  const ratio = Math.min(avgWidth, avgHeight) / Math.max(avgWidth, avgHeight)
  if (ratio < 0.55 || ratio > 0.88) return false

  const area =
    Math.abs(
      tl.x * tr.y -
        tr.x * tl.y +
        (tr.x * br.y - br.x * tr.y) +
        (br.x * bl.y - bl.x * br.y) +
        (bl.x * tl.y - tl.x * bl.y)
    ) / 2

  return { ordered, area }
}

function detectCard(cv, video, workCanvas) {
  const width = DETECT_WIDTH
  const height = Math.round((video.videoHeight * width) / video.videoWidth)

  workCanvas.width = width
  workCanvas.height = height

  const source = new cv.Mat(height, width, cv.CV_8UC4)
  const gray = new cv.Mat()
  const blurred = new cv.Mat()
  const edges = new cv.Mat()
  const dilated = new cv.Mat()
  const kernel = cv.Mat.ones(3, 3, cv.CV_8U)
  const contours = new cv.MatVector()
  const hierarchy = new cv.Mat()

  try {
    const context = workCanvas.getContext('2d', { willReadFrequently: true })
    context.drawImage(video, 0, 0, width, height)

    const image = context.getImageData(0, 0, width, height)
    source.data.set(image.data)

    cv.cvtColor(source, gray, cv.COLOR_RGBA2GRAY)
    cv.GaussianBlur(gray, blurred, new cv.Size(5, 5), 0)

    // 白背景＋1〜2重スリーブで薄い境界も拾い、わずかな途切れを膨張で繋ぐ
    cv.Canny(blurred, edges, 22, 90)
    cv.dilate(edges, dilated, kernel, new cv.Point(-1, -1), 1)

    cv.findContours(
      dilated,
      contours,
      hierarchy,
      cv.RETR_EXTERNAL,
      cv.CHAIN_APPROX_SIMPLE
    )

    let best = null
    let bestScore = -Infinity
    const centerXTarget = width / 2
    const centerYTarget = height / 2
    const maxDist = Math.hypot(centerXTarget, centerYTarget)

    for (let i = 0; i < contours.size(); i++) {
      const contour = contours.get(i)
      const perimeter = cv.arcLength(contour, true)
      const approx = new cv.Mat()

      cv.approxPolyDP(contour, approx, 0.03 * perimeter, true)

      if (approx.rows === 4 && cv.isContourConvex(approx)) {
        const points = []
        for (let j = 0; j < 4; j++) {
          points.push({
            x: approx.data32S[j * 2],
            y: approx.data32S[j * 2 + 1],
          })
        }

        const checked = isCardLikeQuad(points)
        if (checked) {
          const { ordered, area } = checked
          const centerX = ordered.reduce((sum, p) => sum + p.x, 0) / 4
          const centerY = ordered.reduce((sum, p) => sum + p.y, 0) / 4

          const distFromCenter = Math.hypot(
            centerX - centerXTarget,
            centerY - centerYTarget
          )
          const centerScore = 1 - distFromCenter / maxDist
          const areaScore = area / (width * height)

          // スリーブ込みで一番外側の大きな枠を優先する
          const score = areaScore * 5.0 + centerScore * 0.1

          if (score > bestScore) {
            bestScore = score
            best = {
              points: ordered,
              area,
              centerX,
              centerY,
            }
          }
        }
      }

      approx.delete()
      contour.delete()
    }

    return best
  } finally {
    source.delete()
    gray.delete()
    blurred.delete()
    edges.delete()
    dilated.delete()
    kernel.delete()
    contours.delete()
    hierarchy.delete()
  }
}

function cropCard(cv, video, points, fullCanvas, resultCanvas) {
  const detectHeight = Math.round(
    (video.videoHeight * DETECT_WIDTH) / video.videoWidth
  )
  const scaleX = video.videoWidth / DETECT_WIDTH
  const scaleY = video.videoHeight / detectHeight

  const source = new cv.Mat(
    video.videoHeight,
    video.videoWidth,
    cv.CV_8UC4
  )

  fullCanvas.width = video.videoWidth
  fullCanvas.height = video.videoHeight

  const context = fullCanvas.getContext('2d', { willReadFrequently: true })
  context.drawImage(video, 0, 0)

  source.data.set(
    context.getImageData(0, 0, fullCanvas.width, fullCanvas.height).data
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
      db
