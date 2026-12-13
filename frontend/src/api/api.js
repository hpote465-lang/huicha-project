/**
 * api.js —— 后端 REST 接口封装
 *
 * ★ baseURL 留空：
 *   开发期 Vite 把 /api 代理到 http://localhost:8000；
 *   生产期后端与前端同源托管，也是 /api/xxx。
 *   两种情况都不需要写死地址。
 *
 * ★ 统一错误处理：
 *   所有请求失败都会 console.error 并抛出**可读的中文错误信息**，
 *   绝不静默吞掉 —— 否则界面上只会看到「没反应」，没法定位问题。
 */
import axios from 'axios'

export function wsUrl (path = '/ws') {
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
  return `${protocol}//${window.location.host}${path}`
}

const http = axios.create({
  baseURL: '',
  timeout: 20000,
  headers: { 'Content-Type': 'application/json' }
})

/** 后端 FastAPI 的错误体：{detail: "..."} */
function extractMessage (err, fallback) {
  const d = err && err.response && err.response.data
  if (typeof d === 'string' && d.trim()) return d.trim()
  if (d && typeof d.detail === 'string' && d.detail.trim()) return d.detail.trim()
  if (d && typeof d.message === 'string' && d.message.trim()) return d.message.trim()
  if (err && err.code === 'ECONNABORTED') return '请求超时，后端响应过慢'
  if (err && err.message && /Network Error/i.test(err.message)) {
    return '无法连接后端服务，请确认后端已启动（默认 http://localhost:8000）'
  }
  return fallback
}

/**
 * 包一层：失败 → console.error + 抛中文 Error。
 * @param {Promise} p        axios promise
 * @param {string} fallback   没有后端提示时的兜底文案
 */
async function wrap (p, fallback) {
  try {
    return await p
  } catch (err) {
    const msg = extractMessage(err, fallback)
    console.error('[api] ' + fallback + ' → ' + msg, err)
    const e = new Error(msg)
    e.cause = err
    e.status = err && err.response ? err.response.status : 0
    throw e
  }
}

/** 后端是否可达（用于区分「连着后端」和「演示模式」） */
function isOffline (err) {
  return !err || !err.status || err.status === 0
}

/* ------------------------------------------------------------------ */
/* 系统                                                                  */
/* ------------------------------------------------------------------ */

/** 健康检查 —— 后端是否在线 */
export function getHealth () {
  return wrap(http.get('/api/health'), '健康检查失败')
}

/* ------------------------------------------------------------------ */
/* 启停                                                                  */
/* ------------------------------------------------------------------ */

/**
 * 启动分析
 * @param {{source?:'mock'|'upload'|'camera', model?:string, precision?:string, camera_index?:number}} opts
 */
export function startAnalysis (opts = {}) {
  const body = {}
  if (opts.source) body.source = opts.source
  if (opts.model) body.model = opts.model
  if (opts.precision) body.precision = opts.precision
  if (opts.camera_index != null) body.camera_index = opts.camera_index
  return wrap(http.post('/api/start', body), '启动分析失败')
}

/** 停止分析 */
export function stopAnalysis () {
  return wrap(http.post('/api/stop'), '停止分析失败')
}

/**
 * 上传课堂视频（multipart，字段名 file）
 * @param {File} file
 * @param {(pct:number)=>void} onProgress 0~100
 */
export function uploadVideo (file, onProgress) {
  const fd = new FormData()
  fd.append('file', file, file.name)
  return wrap(http.post('/api/upload', fd, {
    headers: { 'Content-Type': 'multipart/form-data' },
    timeout: 300000,                       // 视频文件大，超时放宽
    onUploadProgress: e => {
      if (!onProgress || !e.total) return
      onProgress(Math.round(e.loaded / e.total * 100))
    }
  }), '上传视频失败')
}

/* ------------------------------------------------------------------ */
/* 摄像头                                                                */
/* ------------------------------------------------------------------ */

/** 开启本机摄像头 */
export function startCamera (device = 0) {
  return wrap(http.post('/api/camera', { device }), '开启摄像头失败')
}

/** 关闭本机摄像头 */
export function stopCamera () {
  return wrap(http.post('/api/camera/stop'), '关闭摄像头失败')
}

/** 枚举可用摄像头 */
export function listCameraDevices () {
  return wrap(http.get('/api/camera/devices'), '获取摄像头列表失败')
}

/* ------------------------------------------------------------------ */
/* 配置（阈值）                                                          */
/* ------------------------------------------------------------------ */

/** 读取后端当前阈值 */
export function getConfig () {
  return wrap(http.get('/api/config'), '读取配置失败')
}

/**
 * 保存阈值（只传要改的字段）
 * @param {Object} patch 形如 {gazeGate: 40.5, attentionGate: 0.5}
 */
export function setConfig (patch) {
  return wrap(http.post('/api/config', patch || {}), '保存配置失败')
}

/** setConfig 的别名（后端 /api/settings 与 /api/config 等价） */
export function setSettings (patch) {
  return wrap(http.post('/api/settings', patch || {}), '保存配置失败')
}

/* ------------------------------------------------------------------ */
/* 行为模型开关（12 类实验模型）                                          */
/* ------------------------------------------------------------------ */

/** 读取实验模型开关状态与精度限定 */
export function getBehaviorModel () {
  return wrap(http.get('/api/behavior-model'), '读取行为模型开关失败')
}

/**
 * 切换 12 类实验模型开关（即时生效并持久化）
 * @param {boolean} enabled true=双路并行输出；false=仅 3 类主模型
 */
export function setBehaviorModel (enabled) {
  return wrap(http.post('/api/behavior-model', { enabled: Boolean(enabled) }),
    '切换行为模型开关失败')
}

/* ------------------------------------------------------------------ */
/* 人脸库                                                                */
/* ------------------------------------------------------------------ */

/** 人脸库列表 + 概览 */
export function getRoster () {
  return wrap(http.get('/api/roster'), '读取人脸库失败')
}

/**
 * 登记人脸（multipart：name + file）
 * @param {string} name
 * @param {File}   file  jpg/png 人脸照片
 */
export function enrollFace (name, file) {
  const fd = new FormData()
  fd.append('name', name)
  fd.append('file', file, file.name)
  return wrap(http.post('/api/roster', fd, {
    headers: { 'Content-Type': 'multipart/form-data' },
    timeout: 60000
  }), '登记人脸失败')
}

/**
 * 登记人脸特征（JSON：已算好的特征向量）
 * @param {string} name
 * @param {number[][]} encodings 128 维 dlib 特征
 */
export function enrollFeatures (name, encodings) {
  return wrap(http.post('/api/roster', { name, encodings }), '登记人脸特征失败')
}

/**
 * 登记人脸特征（JSON：136 点关键点，后端算几何描述子）
 * @param {string} name
 * @param {number[][]} keypoints 每项 [136,3]
 */
export function enrollKeypoints (name, keypoints) {
  return wrap(http.post('/api/roster', { name, keypoints }), '登记人脸关键点失败')
}

/** 删除身份 */
export function deleteIdentity (name) {
  return wrap(http.delete('/api/roster/' + encodeURIComponent(name)), '删除身份失败')
}

/* ------------------------------------------------------------------ */
/* 报表 / 导出                                                          */
/* ------------------------------------------------------------------ */

/** 综合报告（JSON） */
export function getReport () {
  return wrap(http.get('/api/report'), '获取报表失败')
}

/** 出勤明细 */
export function getAttendance () {
  return wrap(http.get('/api/attendance'), '获取出勤数据失败')
}

/** 行为累计占比 */
export function getBehaviors () {
  return wrap(http.get('/api/behaviors'), '获取行为统计失败')
}

/** 已结束的匿名会话列表（仅聚合统计） */
export function getSessions () {
  return wrap(http.get('/api/sessions'), '获取历史会话失败')
}

/** 单个匿名会话详情 */
export function getSession (id) {
  return wrap(http.get('/api/sessions/' + encodeURIComponent(id)), '获取会话详情失败')
}

/** 删除一份匿名会话汇总 */
export function deleteSession (id) {
  return wrap(http.delete('/api/sessions/' + encodeURIComponent(id)), '删除历史会话失败')
}

/**
 * 下载 CSV（二进制 Blob）
 * @param {string} url  '/api/report.csv' | '/api/export.csv'
 * @param {string} filename 本地保存名
 */
export async function downloadCsv (url, filename) {
  const res = await wrap(http.get(url, { responseType: 'blob', timeout: 60000 }),
    '下载 CSV 失败')
  saveBlob(res.data, filename)
  return res
}

/** 把 Blob 触发成浏览器下载 */
export function saveBlob (blob, filename) {
  const href = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = href
  a.download = filename
  document.body.appendChild(a)
  a.click()
  document.body.removeChild(a)
  // 交回浏览器下载后再撤销，避免立即 revoke 导致下载失败
  setTimeout(() => URL.revokeObjectURL(href), 3000)
}

/** 本地兜底：把 CSV 文本存成文件（演示模式用） */
export function saveCsvText (text, filename) {
  // 带 BOM，Excel 直接打开不乱码
  saveBlob(new Blob(['﻿' + text], { type: 'text/csv;charset=utf-8' }), filename)
}

export const api = {
  getHealth,
  startAnalysis,
  stopAnalysis,
  uploadVideo,
  startCamera,
  stopCamera,
  listCameraDevices,
  getConfig,
  setConfig,
  setSettings,
  getBehaviorModel,
  setBehaviorModel,
  getRoster,
  enrollFace,
  enrollFeatures,
  enrollKeypoints,
  deleteIdentity,
  getReport,
  getAttendance,
  getBehaviors,
  getSessions,
  getSession,
  deleteSession,
  downloadCsv,
  saveBlob,
  saveCsvText
}

export { isOffline }
export default api
