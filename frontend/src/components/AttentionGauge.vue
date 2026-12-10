<template>
  <section class="panel">
    <div class="panel-head">
      <h2 class="panel-title">专注度评估</h2>
      <span class="tag tag-warn">未标定</span>
      <span class="panel-hint">仅几何特征，不作成绩依据</span>
    </div>

    <div class="panel-body">
      <div class="flex items-end justify-between gap-3">
        <div class="flex items-baseline gap-2">
          <span class="num text-[40px] leading-none text-ink">{{ value.toFixed(2) }}</span>
          <span class="text-[12px] text-ink-3">全班几何均值</span>
        </div>
        <span class="text-[13px] font-medium" :style="{ color: level.color }">{{ level.name }}档</span>
      </div>

      <div class="mt-4">
        <div class="flex h-2 rounded-full overflow-hidden">
          <span v-for="b in bands" :key="b.name" class="h-full" :style="{ width: b.width, background: b.color, opacity: 0.3 }"></span>
        </div>
        <div class="relative h-3 -mt-2.5">
          <span class="absolute top-0 w-0.5 h-3 bg-ink" :style="{ left: `calc(${clamped * 100}% - 1px)` }"></span>
        </div>
        <div class="relative h-4 mt-1 text-[11px] text-ink-3 num">
          <span v-for="t in ticks" :key="t" class="absolute"
                :class="t === 0 ? '' : t === 1 ? '-translate-x-full' : '-translate-x-1/2'"
                :style="{ left: t * 100 + '%' }">{{ t }}</span>
        </div>
      </div>

      <dl class="mt-4 divide-y divide-line-soft text-[13px]">
        <div class="flex justify-between py-2">
          <dt class="text-ink-2">有效目标</dt><dd class="num text-ink">{{ validCount }}</dd>
        </div>
        <div class="flex justify-between py-2">
          <dt class="text-ink-2">头部俯仰均值</dt><dd class="num text-ink">{{ pitch.toFixed(1) }}°</dd>
        </div>
        <div class="flex justify-between py-2">
          <dt class="text-ink-2">评分数（0–100）</dt><dd class="num text-ink">{{ (value * 100).toFixed(1) }}</dd>
        </div>
        <div class="flex justify-between py-2">
          <dt class="text-ink-2">身份识别</dt><dd class="text-ink-2">匿名模式，不运行</dd>
        </div>
        <div class="flex justify-between py-2">
          <dt class="text-ink-2">表情识别</dt><dd class="text-ink-2">未接入</dd>
        </div>
      </dl>
    </div>
  </section>
</template>

<script setup>
import { computed } from 'vue'
import { store, avgAttention } from '../data/store'
import { LEVELS } from '../data/constants'

const BANDS = [
  { name: '差', from: 0, to: 0.28 },
  { name: '中', from: 0.28, to: 0.45 },
  { name: '良', from: 0.45, to: 0.72 },
  { name: '优', from: 0.72, to: 1 }
]
const ticks = [0, 0.28, 0.45, 0.72, 1]

const value = computed(() => avgAttention.value)
const clamped = computed(() => Math.min(1, Math.max(0, value.value)))
const bands = BANDS.map((b, i) => ({ ...b, width: (b.to - b.from) * 100 + '%', color: LEVELS[3 - i].color }))
const level = computed(() => {
  const v = value.value
  return v > 0.72 ? LEVELS[0] : v > 0.45 ? LEVELS[1] : v > 0.28 ? LEVELS[2] : LEVELS[3]
})
const pitch = computed(() => {
  const p = store.people.filter(x => x.present && x.pitch !== null && x.pitch !== undefined)
  return p.length ? p.reduce((s, x) => s + Number(x.pitch), 0) / p.length : 0
})
const validCount = computed(() => store.people.filter(x => x.present && Number(x.attention) > 0).length)
</script>
