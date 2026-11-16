<template>
  <div class="min-h-screen bg-gray-50">
    <AppHeader />
    <main class="max-w-[1600px] mx-auto px-6 py-6">
      <router-view v-slot="{ Component }">
        <transition name="page" mode="out-in">
          <component :is="Component" />
        </transition>
      </router-view>
    </main>
    <footer class="text-center text-xs text-gray-400 py-6">
      慧察 · 项目总方案 v1.0 ｜ 数据与模型仅在本机处理，不上传任何服务器
    </footer>
  </div>
</template>

<script setup>
import AppHeader from './components/AppHeader.vue'
</script>

<style>
.page-enter-active, .page-leave-active { transition: opacity .18s ease, transform .18s ease; }
.page-enter-from { opacity: 0; transform: translateY(8px); }
.page-leave-to { opacity: 0; transform: translateY(-6px); }
</style>
