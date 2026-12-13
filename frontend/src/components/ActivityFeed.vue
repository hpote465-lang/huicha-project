<template>
  <section class="panel overflow-hidden">
    <div class="panel-head">
      <h2 class="panel-title">课堂动态</h2>
      <span class="tag">{{ rows.length }} 条</span>
      <span class="panel-hint">轨迹出现与行为变化 · 仅当前会话</span>
    </div>

    <div v-if="rows.length" class="max-h-[330px] overflow-y-auto">
      <table class="w-full text-[13px]">
        <thead class="sticky top-0 bg-paper-raised z-10">
          <tr class="text-left text-[12px] text-ink-2 border-b border-line">
            <th class="font-medium px-5 py-3">轨迹</th>
            <th class="font-medium py-3">行为变化</th>
            <th class="font-medium py-3 text-right pr-5">视频时间</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="row in rows" :key="row.id" class="border-b border-line-soft last:border-0">
            <td class="px-5 py-3">
              <span class="num font-medium text-ink">{{ row.track_id }}</span>
            </td>
            <td class="py-3">
              <div class="flex items-center gap-2 flex-wrap">
                <span v-if="row.model === 'exp'"
                      class="text-[10px] px-1.5 py-0.5 rounded-ctl border border-ochre-200 text-ochre-700 bg-ochre-50">实验</span>
                <template v-if="row.from === null">
                  <i class="w-2 h-2 rounded-full" :style="{ background: color(row.to, row.model) }"></i>
                  <span class="text-ink-2">进入画面，当前为</span>
                  <span class="tag" :style="{ color: color(row.to, row.model) }">{{ name(row.to) }}</span>
                </template>
                <template v-else>
                  <span class="text-ink-2">{{ name(row.from) }}</span>
                  <span class="text-ink-3">→</span>
                  <span class="tag" :style="{ color: color(row.to, row.model) }">{{ name(row.to) }}</span>
                </template>
              </div>
            </td>
            <td class="py-3 pr-5 text-right num text-[12px] text-ink-3">{{ time(row.t) }}</td>
          </tr>
        </tbody>
      </table>
    </div>
    <div v-else class="px-5 py-8 text-center">
      <p class="text-[13px] text-ink-2">启动真实视频后，这里记录匿名轨迹的出现与行为变化。</p>
      <p class="mt-1 text-[12px] text-ink-3">不生成模拟行为，也不保存学生身份。</p>
    </div>
  </section>
</template>

<script setup>
/**
 * 课堂动态表。
 *
 * 组件结构参考 Namit-Adhikari/smart-cctv-monitoring-system 的 ActivityLog.tsx
 * （AGPL-3.0），2026-12-10 移植为 Vue 3 并改用慧察真实 WebSocket 数据。
 * 原项目的模拟日志、Ant Design 表格与行为配色均未使用。
 */
import { computed } from 'vue'
import { store } from '../data/store'
import { BEHAVIORS, BEHAVIOR_COLORS, BEHAVIOR_FALLBACK, EXP_BEHAVIOR_COLORS } from '../data/constants'

const rows = computed(() => store.activity || [])
const name = id => BEHAVIORS[id] || '未知'
const color = (id, model) =>
  (model === 'exp' ? EXP_BEHAVIOR_COLORS[id] : BEHAVIOR_COLORS[id]) || BEHAVIOR_FALLBACK
const time = value => {
  const total = Math.max(0, Number(value || 0))
  const min = Math.floor(total / 60)
  const sec = Math.floor(total % 60)
  return `${String(min).padStart(2, '0')}:${String(sec).padStart(2, '0')}`
}
</script>
