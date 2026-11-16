/**
 * console-check.mjs —— 用 Chrome DevTools Protocol 抓页面控制台输出与异常
 * 用法：node console-check.mjs <url> [等待毫秒]
 * 需要 Node 18+（用到内置 fetch 与 WebSocket）
 */
import { spawn } from 'node:child_process'
import { setTimeout as sleep } from 'node:timers/promises'

const URL_ = process.argv[2] || 'http://localhost:5174/'
const WAIT = Number(process.argv[3] || 9000)
const SHOT = process.argv[4] || ''      // 传入图片路径则顺便整页截图
const PORT = 9333
const CHROME = process.env.LOCALAPPDATA + '\\Google\\Chrome\\Application\\chrome.exe'

const chrome = spawn(CHROME, [
  '--headless=new', '--disable-gpu', '--no-sandbox', '--hide-scrollbars',
  '--window-size=1600,1200',
  `--remote-debugging-port=${PORT}`, '--remote-allow-origins=*',
  '--user-data-dir=' + (process.env.TEMP || 'C:/Temp') + '\\hc-console-profile',
  'about:blank'
], { stdio: 'ignore' })

const cleanup = () => { try { chrome.kill() } catch (e) {} }
process.on('exit', cleanup)

async function targetWs () {
  for (let i = 0; i < 40; i++) {
    try {
      const list = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json()
      const page = list.find(t => t.type === 'page')
      if (page) return page.webSocketDebuggerUrl
    } catch (e) { /* 还没起来 */ }
    await sleep(250)
  }
  throw new Error('Chrome 调试端口未就绪')
}

const wsUrl = await targetWs()
const ws = new WebSocket(wsUrl)
let id = 0
const pending = new Map()
const logs = []

function send (method, params = {}) {
  const msgId = ++id
  ws.send(JSON.stringify({ id: msgId, method, params }))
  return new Promise(res => pending.set(msgId, res))
}

ws.onmessage = ev => {
  const m = JSON.parse(ev.data)
  if (m.id && pending.has(m.id)) { pending.get(m.id)(m.result); pending.delete(m.id); return }
  if (m.method === 'Runtime.consoleAPICalled') {
    const txt = (m.params.args || []).map(a =>
      a.value !== undefined ? a.value : (a.description || a.type)).join(' ')
    logs.push({ lvl: m.params.type, txt })
  } else if (m.method === 'Runtime.exceptionThrown') {
    const d = m.params.exceptionDetails
    logs.push({
      lvl: 'EXCEPTION',
      txt: (d.exception && (d.exception.description || d.exception.value)) ||
           d.text || 'unknown error'
    })
  } else if (m.method === 'Log.entryAdded') {
    const e = m.params.entry
    if (e.level === 'error' || e.level === 'warning') {
      logs.push({ lvl: e.level.toUpperCase(), txt: `${e.text} ${e.url || ''}` })
    }
  }
}

await new Promise(r => { ws.onopen = r })
await send('Runtime.enable')
await send('Log.enable')
await send('Page.enable')
await send('Page.navigate', { url: URL_ })
await sleep(WAIT)

console.log('===== 页面：' + URL_ + ' =====')
if (!logs.length) console.log('（无 console 输出 / 无异常）')
logs.forEach(l => console.log(`[${l.lvl}] ${l.txt}`))

// 顺带报告 #app 是否渲染出内容
const r = await send('Runtime.evaluate', {
  expression: `(function(){var a=document.getElementById('app');
    return JSON.stringify({children:a?a.children.length:-1,
      text:a?(a.innerText||'').slice(0,200):'',
      h:document.body.scrollHeight});})()`,
  returnByValue: true
})
console.log('===== #app 状态 =====')
console.log(r && r.result && r.result.value)

// 整页截图：用 CDP 而非 --virtual-time-budget，避免与页面定时器打架
if (SHOT) {
  const fs = await import('node:fs')
  const m = await send('Page.getLayoutMetrics')
  const h = Math.min(Math.ceil(m.cssContentSize.height), 12000)
  const w = Math.ceil(m.cssContentSize.width)
  const shot = await send('Page.captureScreenshot', {
    format: 'png',
    captureBeyondViewport: true,
    clip: { x: 0, y: 0, width: w, height: h, scale: 1 }
  })
  fs.writeFileSync(SHOT, Buffer.from(shot.data, 'base64'))
  console.log('===== 截图 =====')
  console.log(SHOT, w + 'x' + h)
}

ws.close()
cleanup()
process.exit(0)
