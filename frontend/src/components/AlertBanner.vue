<template>
  <transition name="alert-slide">
    <section v-if="visible && latest" class="rounded-panel border border-ochre-200 bg-ochre-50 px-4 py-3 flex items-start gap-3">
      <div class="mt-0.5 text-ochre-700">
        <el-icon :size="20"><WarningFilled /></el-icon>
      </div>
      <div class="min-w-0 flex-1">
        <div class="text-[13px] font-semibold text-ochre-700">
          {{ latest.label }} · {{ latest.track_id }}
        </div>
        <p class="mt-0.5 text-[12px] text-ochre-700 leading-relaxed">
          发生时间 {{ latest.t }}<template v-if="latest.value">，证据值 {{ latest.value }}</template><template v-if="Number(latest.duration_s) > 0">，持续 {{ latest.duration_s }} 秒</template>。
          该事件来自未标定阈值，只供演示观察，不作为学生评价依据。
        </p>
      </div>
      <button type="button" class="btn btn-line btn-sm shrink-0" @click="visible = false">收起</button>
    </section>
  </transition>
</template>

<script setup>
/**
 * 真实事件提示条。
 *
 * 呈现方式参考 Namit-Adhikari/smart-cctv-monitoring-system 的 AlertBanner.tsx
 * （AGPL-3.0），2026-12-10 移植为 Vue 3。
 * 已移除原项目的连续帧模拟计时，只展示后端实际产生的 DispersionEvent。
 */
import { computed, ref, watch } from 'vue'
import { WarningFilled } from '@element-plus/icons-vue'
import { store } from '../data/store'

const latest = computed(() => (store.events || [])[0] || null)
const visible = ref(false)

watch(() => latest.value?.event_id, id => {
  if (id !== undefined && id !== null) visible.value = true
}, { immediate: true })
</script>

<style scoped>
.alert-slide-enter-active,
.alert-slide-leave-active { transition: opacity .18s ease, transform .18s ease; }
.alert-slide-enter-from,
.alert-slide-leave-to { opacity: 0; transform: translateY(-6px); }
</style>
