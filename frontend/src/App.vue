<template>
  <div class="min-h-screen flex flex-col bg-paper">
    <AppHeader />
    <main class="flex-1 w-full max-w-[1600px] mx-auto px-5 py-6">
      <router-view v-slot="{ Component }">
        <transition name="page" mode="out-in">
          <component :is="Component" />
        </transition>
      </router-view>
    </main>
    <footer class="w-full max-w-[1600px] mx-auto px-5 py-5 border-t border-line text-[12px] text-ink-3">
      慧察 · 课堂专注度评估与行为智能感知平台　｜　视频与模型只在本机处理，不上传任何服务器
    </footer>
  </div>
</template>

<script setup>
import { onMounted } from 'vue'
import AppHeader from './components/AppHeader.vue'
import { connectWebSocket } from './data/store'
onMounted(connectWebSocket)
</script>
