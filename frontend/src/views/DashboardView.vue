<template>
  <div class="animate-fade-in space-y-6">

    <!-- ===== Hero 横幅：借鉴 mxre.cn 首页的沉浸式大图 + 浮出统计卡 ===== -->
    <section class="hero">
      <div class="hero-inner px-8 pt-9 pb-16">
        <div class="flex flex-wrap items-start gap-6">
          <div class="min-w-0">
            <span class="hero-badge">
              <span class="w-1.5 h-1.5 rounded-full bg-cyan-300"></span>
              课堂行为智能感知平台
            </span>
            <h1 class="hero-title">慧察 · 课堂实时分析</h1>
            <p class="hero-sub">专注度量化评估 · 15 类课堂行为识别 · 注意力分散双路判定</p>
          </div>

          <div class="flex-1"></div>

          <div class="text-right leading-tight pt-1">
            <div class="text-2xl font-bold num">{{ clock }}</div>
            <div class="text-xs text-white/50 mt-0.5">2026年10月27日 星期一</div>
            <div class="mt-3 flex items-center gap-2 justify-end">
              <span class="hero-badge !text-[11px]">
                <span class="w-1.5 h-1.5 rounded-full"
                      :class="store.connected ? 'bg-green-300' : 'bg-amber-300'"></span>
                {{ store.connected ? '后端已连接' : '演示模式' }}
              </span>
              <span class="hero-badge !text-[11px] num">{{ store.fps.toFixed(1) }} FPS</span>
            </div>
          </div>
        </div>
      </div>
    </section>

    <!-- Hero 底部浮出的统计卡 -->
    <div class="-mt-11 px-8 relative z-20 grid grid-cols-2 md:grid-cols-4 gap-4">
      <div v-for="s in stats" :key="s.label" class="stat-tile">
        <div class="stat-num">{{ s.value }}<small v-if="s.unit">{{ s.unit }}</small></div>
        <div class="stat-label">{{ s.label }}</div>
      </div>
    </div>

    <!-- ===== 控制条 ===== -->
    <div class="card !p-4 flex flex-wrap items-center gap-x-6 gap-y-3">
      <div class="flex items-center gap-2.5">
        <span class="text-xs text-gray-500 shrink-0">数据源</span>
        <button v-for="s in sources" :key="s.v" class="chip"
                :class="{ active: store.source === s.v }"
                :disabled="busySource"
                @click="pickSource(s.v)">{{ s.t }}</button>
      </div>
      <div class="flex items-center gap-2.5">
        <span class="text-xs text-gray-500 shrink-0">模型</span>
        <select v-model="store.model" class="input-primary !w-auto !py-1.5 !text-[13px]"
                :disabled="busySource" @change="applyModel">
          <option value="rtmpose-m">RTMPose-M · Halpe-136</option>
          <option value="rtmpose-l">RTMPose-L · Halpe-136</option>
          <option value="int8">RTMPose-M · INT8（边缘）</option>
        </select>
      </div>
      <div class="flex items-center gap-2.5">
        <span class="text-xs text-gray-500 shrink-0">精度</span>
        <button v-for="p in precisions" :key="p.v" class="chip"
                :class="{ active: store.precision === p.v }"
                :disabled="busySource" @click="applyPrecision(p.v)">{{ p.t }}</button>
      </div>

      <div class="flex-1"></div>
      <span class="badge badge-info">ONNX Runtime · TensorRT</span>
      <button class="btn-outline !px-3.5 !py-2 disabled:opacity-60" :disabled="busyExport" @click="exportCsv">
        <el-icon class="mr-1"><Download /></el-icon>{{ busyExport ? '导出中…' : '导出报表' }}
      </button>
      <button class="btn-outline !px-3.5 !py-2" @click="toggleFullscreen">
        <el-icon class="mr-1"><FullScreen /></el-icon>{{ isFullscreen ? '退出全屏' : '全屏模式' }}
      </button>
    </div>

    <!-- 隐藏的文件选择框：上传课堂视频用 -->
    <input ref="fileInput" type="file" accept="video/*" class="hidden" @change="onFilePicked" />

    <!-- 上传进度条 -->
    <div v-if="uploadPct !== null" class="card !p-4">
      <div class="flex items-center gap-4">
        <span class="text-sm text-gray-600 shrink-0">正在上传课堂视频</span>
        <el-progress :percentage="uploadPct" :stroke-width="10" class="flex-1" />
      </div>
    </div>

    <!-- ===== 主栅格 ===== -->
    <div class="grid gap-6" style="grid-template-columns:minmax(0,1.62fr) minmax(340px,1fr)">
      <div class="space-y-6">
        <LiveView ref="liveView" />
        <AttentionChart />
      </div>
      <div class="space-y-6">
        <AttentionGauge />
        <BehaviorBars mode="instant" />
      </div>
    </div>

    <!-- ===== 出勤摘要：看板唯一保留的摘要卡，完整明细去专页 ===== -->
    <section class="card !p-0">
      <div class="flex items-center gap-3 px-6 py-4 border-b border-gray-100">
        <h2 class="panel-title">课堂出勤摘要</h2>
        <span class="badge badge-success">{{ present }} / {{ people.length }} 到场</span>
        <span class="text-xs text-gray-400">画面中红色虚线框标记的是注意力分散目标</span>
        <router-link to="/roster"
                     class="ml-auto text-xs text-primary-600 hover:text-primary-700 transition-colors">
          查看全部 →
        </router-link>
      </div>
      <div class="p-6">
        <div class="flex items-center gap-6 flex-wrap">
          <div class="flex items-baseline gap-1">
            <span class="text-3xl font-bold num text-gray-900">{{ present }}</span>
            <span class="text-sm text-gray-400">/ {{ people.length }} 人 · 到课率 {{ rate }}%</span>
          </div>
          <div class="grid grid-cols-8 gap-2 sm:grid-cols-12 flex-1 min-w-0">
            <div v-for="p in people" :key="p.track_id"
                 class="w-8 h-8 rounded-lg flex items-center justify-center text-xs font-bold"
                 :style="p.present
                   ? 'background:linear-gradient(135deg,#38bdf8,#7c3aed);color:#fff'
                   : 'background:#e2e8f0;color:#94a3b8'"
                 :title="p.name + (p.present ? '（已识别）' : '（未出现）')">{{ p.name.slice(0, 1) }}</div>
          </div>
        </div>
      </div>
    </section>
  </div>
</template>

<script setup>
import { computed, onMounted, onUnmounted, ref } from 'vue'
import { ElMessage } from 'element-plus'
import { Download, FullScreen } from '@element-plus/icons-vue'
import {
  store, syncConfig, startAnalysis,
  uploadVideo, startCamera, startMock
} from '../data/store'
import { downloadCsv, saveCsvText } from '../api/api'
import LiveView from '../components/LiveView.vue'
import AttentionGauge from '../components/AttentionGauge.vue'
import AttentionChart from '../components/AttentionChart.vue'
import BehaviorBars from '../components/BehaviorBars.vue'

/* 出勤摘要 */
const people = computed(() => store.people || [])
const present = computed(() => people.value.filter(p => p.present).length)
const rate = computed(() => (present.value / (people.value.length || 1) * 100).toFixed(1))

const sources = [
  { v: 'mock', t: '演示模式' },
  { v: 'upload', t: '上传课堂视频' },
  { v: 'camera', t: '本机摄像头' }
]
const precisions = [{ v: 'fp16', t: 'FP16' }, { v: 'int8', t: 'INT8' }]

/* Hero 统计卡：只放「运行态」指标 —— 与各专页的统计指标不重叠 */
const stats = computed(() => [
  { value: String(store.present || 0), unit: ' 人', label: '当前在座学生' },
  { value: String(Math.floor(store.frame / 2)), unit: ' s', label: '已分析时长' },
  { value: store.fps.toFixed(1), unit: ' FPS', label: '当前处理帧率' },
  { value: String(present.value), unit: ' 人', label: '已核验身份' }
])

const clock = ref('')
let timer = null
onMounted(() => {
  const upd = () => { clock.value = new Date().toTimeString().slice(0, 8) }
  upd(); timer = setInterval(upd, 1000)
  // 页面加载时拉一次后端阈值 → 画面高亮立刻用后端真值
  syncConfig()
})
onUnmounted(() => { if (timer) clearInterval(timer) })

/* ================================================================
 * 数据源切换
 * ================================================================ */
const busySource = ref(false)
const busyExport = ref(false)
const uploadPct = ref(null)
const fileInput = ref(null)
const liveView = ref(null)

/** 切换数据源 */
async function pickSource (v) {
  if (busySource.value) return
  if (v === 'upload') {
    // 选文件 → 上传 → 后端自动以 upload 源开始分析
    fileInput.value && fileInput.value.click()
    return
  }
  busySource.value = true
  try {
    if (v === 'camera') {
      // 先查有没有摄像头，没有就给出中文提示，别白跑一趟
      const ok = await startCamera(0)
      if (ok) {
        store.source = 'camera'
        ElMessage.success('已开启本机摄像头')
      } else {
        ElMessage.error(store.lastError || '无法开启摄像头（未检测到可用设备）')
      }
      return
    }
    // 演示模式
    const ok = await startAnalysis({ source: 'mock' })
    if (ok) {
      store.source = 'mock'
      ElMessage.success('已切换到演示模式（后端仿真数据源）')
    } else {
      // 后端不可达 → 本地 mock 兜底
      store.source = 'mock'
      startMock()
      ElMessage.warning('后端未连接，已切换为本地演示数据')
    }
  } finally {
    busySource.value = false
  }
}

/** 选了视频文件 */
async function onFilePicked (e) {
  const f = e.target.files && e.target.files[0]
  e.target.value = ''                       // 允许重复选同一个文件
  if (!f) return
  busySource.value = true
  uploadPct.value = 0
  try {
    const ok = await uploadVideo(f, pct => { uploadPct.value = pct })
    if (ok) {
      store.source = 'upload'
      ElMessage.success('视频上传成功，已开始分析')
    } else {
      ElMessage.error(store.lastError || '视频上传失败')
    }
  } finally {
    uploadPct.value = null
    busySource.value = false
  }
}

/** 模型切换：写进 store 并同步给后端 */
async function applyModel () {
  if (!store.running) return
  const ok = await startAnalysis({
    source: store.source, model: store.model, precision: store.precision
  })
  if (ok) ElMessage.success('模型已切换：' + store.model)
  else ElMessage.warning(store.lastError || '模型切换失败，后端未连接')
}

/** 精度切换 */
async function applyPrecision (p) {
  store.precision = p
  if (!store.running) return
  const ok = await startAnalysis({
    source: store.source, model: store.model, precision: store.precision
  })
  if (ok) ElMessage.success('精度已切换：' + p)
  else ElMessage.warning(store.lastError || '精度切换失败，后端未连接')
}

/* ================================================================
 * 全屏
 * ================================================================ */
const isFullscreen = ref(false)

function onFsChange () {
  isFullscreen.value = !!document.fullscreenElement
}

onMounted(() => {
  document.addEventListener('fullscreenchange', onFsChange)
  document.addEventListener('webkitfullscreenchange', onFsChange)
})
onUnmounted(() => {
  document.removeEventListener('fullscreenchange', onFsChange)
  document.removeEventListener('webkitfullscreenchange', onFsChange)
})

/** 全屏切换 —— 必须做异常兜底（部分环境没有 requestFullscreen） */
async function toggleFullscreen () {
  const el = liveView.value && liveView.value.rootEl
  if (!el) {
    ElMessage.error('未找到实时画面容器，无法进入全屏')
    return
  }
  try {
    if (document.fullscreenElement) {
      await document.exitFullscreen()
    } else {
      if (typeof el.requestFullscreen !== 'function') {
        throw new Error('当前浏览器不支持全屏接口（requestFullscreen 不可用）')
      }
      await el.requestFullscreen()
    }
    isFullscreen.value = !!document.fullscreenElement
  } catch (e) {
    console.error('[fullscreen] 切换失败：' + e.message)
    ElMessage.error('无法进入全屏：' + (e.message || '浏览器拒绝了全屏请求'))
  }
}

/* ================================================================
 * 导出报表
 * ================================================================ */
async function exportCsv () {
  if (busyExport.value) return
  busyExport.value = true
  try {
    if (store.connected || store.backendOnline) {
      await downloadCsv('/api/report.csv', '慧察_综合报表.csv')
      ElMessage.success('报表已导出')
      return
    }
    // 本地兜底：前端拼 CSV
    const head = '目标ID,姓名,识别帧数,平均专注度,到课状态\n'
    const rows = people.value.map(p =>
      [p.track_id, p.name, p.present ? Math.round(store.frame * 0.6) : 0,
       p.attention.toFixed(4), p.present ? '到课' : '缺席'].join(',')).join('\n')
    saveCsvText(head + rows, '慧察_综合报表.csv')
    ElMessage.success('报表已导出（本地演示数据）')
  } catch (e) {
    console.error('[export] 导出失败：' + e.message)
    ElMessage.error('导出失败：' + e.message)
  } finally {
    busyExport.value = false
  }
}
</script>
