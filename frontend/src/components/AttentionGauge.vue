<template>
  <div class="card !p-0 overflow-hidden">
    <div class="flex items-center gap-3 px-6 py-4 border-b border-gray-100">
      <h2 class="panel-title">专注度评估</h2>
      <span class="badge badge-info">当前</span>
      <span class="ml-auto text-xs text-gray-400">几何量 + 模糊综合评价</span>
    </div>

    <div class="p-6">
      <div class="flex items-center gap-6">
        <!-- 环形仪表 -->
        <div class="relative shrink-0" style="width:152px;height:152px">
          <div class="absolute inset-2 rounded-full"
               style="background:radial-gradient(circle,rgba(14,165,233,.14),transparent 68%)"></div>
          <svg viewBox="0 0 120 120" class="w-full h-full -rotate-90 gauge-glow relative">
            <defs>
              <linearGradient id="hcGauge" x1="0" y1="0" x2="1" y2="1">
                <stop offset="0%" :stop-color="lv.color" />
                <stop offset="100%" stop-color="#7c3aed" />
              </linearGradient>
            </defs>
            <circle cx="60" cy="60" r="52" fill="none" stroke="#e2e8f0" stroke-width="9"/>
            <circle cx="60" cy="60" r="52" fill="none" stroke="url(#hcGauge)" stroke-width="9"
                    stroke-linecap="round" :stroke-dasharray="C"
                    :stroke-dashoffset="C * (1 - value)"
                    style="transition:stroke-dashoffset .7s cubic-bezier(.22,1,.36,1)"/>
          </svg>
          <div class="absolute inset-0 flex flex-col items-center justify-center">
            <div class="text-[38px] font-bold leading-none num" :style="{ color: lv.color }">
              {{ value.toFixed(2) }}
            </div>
            <span class="badge mt-1" :class="lv.cls">{{ lv.name }}</span>
          </div>
        </div>

        <!-- 指标明细 -->
        <div class="flex-1 min-w-0">
          <div class="metric-row">
            <span class="metric-k">专注度等级</span>
            <span class="metric-v"><span class="badge" :class="lv.cls">{{ lv.name }}</span></span>
          </div>
          <div class="metric-row">
            <span class="metric-k">主导表情</span>
            <span class="metric-v">{{ EXPRS[exprId].name }}</span>
          </div>
          <div class="metric-row">
            <span class="metric-k">头部俯仰</span>
            <span class="metric-v num">{{ pitch.toFixed(1) }}°</span>
          </div>
          <div class="metric-row">
            <span class="metric-k">模糊算子</span>
            <span class="metric-v"><span class="badge badge-info">{{ OPS[opId] }}</span></span>
          </div>
          <div class="metric-row">
            <span class="metric-k">评分数（0–100）</span>
            <span class="metric-v num">{{ (value * 100).toFixed(1) }}</span>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { computed } from 'vue'
import { avgAttention, avgPitch, attentionLevel, dominantExpr } from '../data/store'
import { LEVELS, EXPRS, OPS } from '../data/mock'

const C = 2 * Math.PI * 52
const value = computed(() => avgAttention.value)
const pitch = computed(() => avgPitch.value)
const lv = computed(() => LEVELS[attentionLevel.value])
const exprId = computed(() => dominantExpr.value)
const opId = 3
</script>
