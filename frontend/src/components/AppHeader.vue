<template>
  <header class="sticky top-0 z-30 bg-board-700 text-[#F2F4EE] border-b border-board-900">
    <div class="max-w-[1600px] mx-auto h-14 px-5 flex items-center gap-5">
      <router-link to="/" class="flex items-center gap-2.5 shrink-0">
        <span class="w-7 h-7 rounded-[4px] bg-[#F2F4EE] text-board-800 font-kai text-[17px] leading-none flex items-center justify-center">慧</span>
        <span class="font-kai text-[20px] leading-none tracking-[.18em]">慧察</span>
      </router-link>

      <nav class="hidden lg:flex items-center h-full">
        <router-link v-for="r in navRoutes" :key="r.path" :to="r.path"
                     class="h-full inline-flex items-center px-3 text-[13px] border-b-2 transition-colors"
                     :class="route.path === r.path
                       ? 'text-white border-[#F2F4EE]'
                       : 'text-[#F2F4EE]/70 border-transparent hover:text-white'">
          {{ r.meta.title }}
        </router-link>
      </nav>

      <div class="ml-auto flex items-center gap-2">
        <span class="hidden sm:inline-flex items-center gap-1.5 mr-2 text-[12px] text-[#F2F4EE]/80">
          <i class="live-dot" :class="store.backendOnline ? (store.running ? 'bg-[#E7CE94]' : 'bg-[#8FB5A0]') : 'bg-cinnabar-500'"></i>
          {{ store.backendOnline ? (store.running ? '分析中' : '后端已连接') : '后端未连接' }}
        </span>

        <input ref="fileInput" type="file" accept="video/mp4,video/avi,video/x-msvideo" class="hidden" @change="onUpload" />
        <button class="btn btn-sm border border-white/25 text-[#F2F4EE] hover:bg-white/10" :disabled="busy" @click="fileInput.click()">
          上传视频
        </button>
        <button v-if="store.running" class="btn btn-sm border border-white/25 text-[#F2F4EE] hover:bg-white/10" :disabled="busy" @click="stop">
          停止
        </button>
        <button v-else class="btn btn-sm bg-[#F2F4EE] text-board-800 hover:bg-white" :disabled="busy || !store.backendOnline" @click="start">
          {{ busy ? '处理中…' : '启动真实视频' }}
        </button>
        <router-link to="/settings" title="系统设置"
                     class="w-8 h-8 rounded-ctl inline-flex items-center justify-center text-[#F2F4EE]/75 hover:text-white hover:bg-white/10">
          <el-icon><Setting /></el-icon>
        </router-link>
      </div>
    </div>

    <nav class="lg:hidden flex items-center gap-1 px-5 h-10 border-t border-white/10 overflow-x-auto scrollbar-hide">
      <router-link v-for="r in navRoutes" :key="r.path" :to="r.path"
                   class="px-2.5 py-1 rounded-[3px] text-[12px] whitespace-nowrap"
                   :class="route.path === r.path ? 'bg-white/15 text-white' : 'text-[#F2F4EE]/70'">
        {{ r.meta.title }}
      </router-link>
    </nav>
  </header>
</template>

<script setup>
import { onMounted, ref } from 'vue'
import { useRoute } from 'vue-router'
import { navRoutes } from '../router'
import { ElMessage } from 'element-plus'
import { Setting } from '@element-plus/icons-vue'
import { store, startHealthPolling, startRealVideo, stopAnalysis } from '../data/store'
import { uploadVideo } from '../api/api'

const route = useRoute()
const fileInput = ref(null)
const busy = ref(false)
onMounted(startHealthPolling)

async function start () {
  busy.value = true
  try { await startRealVideo(); ElMessage.success('真实课堂视频已启动') }
  catch (e) { ElMessage.error(e.message) } finally { busy.value = false }
}
async function stop () {
  busy.value = true
  try { await stopAnalysis() } catch (e) { ElMessage.error(e.message) } finally { busy.value = false }
}
async function onUpload (event) {
  const file = event.target.files && event.target.files[0]
  if (!file) return
  busy.value = true
  try { await uploadVideo(file); store.running = true; ElMessage.success('视频已上传，真实分析已启动') }
  catch (e) { ElMessage.error(e.message) } finally { busy.value = false; event.target.value = '' }
}
</script>
