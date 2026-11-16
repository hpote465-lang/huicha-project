<template>
  <header class="nav-bar">
    <div class="max-w-[1600px] mx-auto px-6 h-16 flex items-center gap-8">
      <router-link to="/" class="flex items-center gap-3 shrink-0">
        <span class="w-9 h-9 rounded-xl flex items-center justify-center font-black text-lg text-white"
              style="background:linear-gradient(135deg,#0284c7,#7c3aed);box-shadow:0 4px 16px rgba(2,132,199,.35)">慧</span>
        <span class="text-lg font-extrabold tracking-widest">慧　察</span>
      </router-link>

      <nav class="flex items-center gap-1">
        <router-link v-for="r in navRoutes" :key="r.path" :to="r.path"
                     class="nav-item" active-class="active">{{ r.meta.title }}</router-link>
      </nav>

      <div class="flex-1"></div>

      <div class="flex items-center gap-3">
        <span class="hidden md:inline-flex items-center gap-2 text-xs text-white/70">
          <span class="w-2 h-2 rounded-full" :class="statusDot"></span>
          {{ statusText }}
        </span>
        <span class="hidden lg:inline-flex items-center gap-1.5 text-xs text-white/70 num">
          <span class="text-white/50">帧率</span>{{ store.fps.toFixed(1) }} FPS
        </span>
        <span class="hidden lg:inline-flex items-center gap-1.5 text-xs text-white/70 num">
          <span class="text-white/50">在场</span>{{ store.present }} 人
        </span>
        <span v-if="demoMode"
              class="hidden sm:inline-flex items-center px-2 py-1 rounded-full text-[11px]
                     font-medium bg-amber-400/20 text-amber-200 border border-amber-300/30">
          后端未连接，使用演示数据
        </span>
        <button class="px-4 py-1.5 text-sm font-medium rounded-lg transition-colors disabled:opacity-60 disabled:cursor-not-allowed"
                :class="store.running ? 'bg-white/15 text-white' : 'bg-primary-500 text-white hover:bg-primary-400'"
                :disabled="busy"
                @click="toggle">
          {{ busy ? '处理中…' : (store.running ? '停止分析' : '开始分析') }}
        </button>
      </div>
    </div>
  </header>
</template>

<script setup>
import { computed, onMounted, onUnmounted, ref } from 'vue'
import { ElMessage } from 'element-plus'
import {
  store, connectWS, startMock, stopMock,
  startAnalysis, stopAnalysis, pingBackend, syncConfig
} from '../data/store'
import { navRoutes } from '../router'

let dispose = null
const busy = ref(false)

/* ---- 连接状态：WS 连上 = 真数据；REST 可达 = 后端在线 ---- */
const statusDot = computed(() =>
  store.connected ? 'bg-green-400' : (store.backendOnline ? 'bg-green-400' : 'bg-gray-400'))

const statusText = computed(() => {
  if (store.connected) return '后端已连接'
  if (store.backendOnline) return '后端已连接'
  return '演示模式'
})

/** 后端不可达 → 提示「使用演示数据」 */
const demoMode = computed(() => !store.connected && !store.backendOnline)

onMounted(async () => {
  dispose = connectWS()
  // 先探活：后端在线就不起本地 mock，避免两路数据打架
  const online = await pingBackend()
  if (online) {
    await syncConfig()
  } else {
    // 后端不可达 → 降级为本地演示数据
    startMock()
  }
})
onUnmounted(() => {
  stopMock()
  if (dispose) dispose()
})

/**
 * 开始 / 停止分析。
 * 优先走后端；后端不可达时降级为本地 mock，并提示用户。
 */
async function toggle () {
  if (busy.value) return
  busy.value = true
  try {
    if (store.running) {
      const ok = await stopAnalysis()
      if (ok) {
        ElMessage.success('已停止分析')
      } else {
        // 后端不可达 → 本地停
        stopMock()
        ElMessage.warning('后端未连接，已切换为本地演示模式')
      }
    } else {
      const ok = await startAnalysis({ source: store.source })
      if (ok) {
        ElMessage.success('已开始分析（后端实时数据）')
      } else {
        // 降级：本地 mock
        startMock()
        ElMessage.warning('后端未连接，使用演示数据')
      }
    }
  } finally {
    busy.value = false
  }
}
</script>
