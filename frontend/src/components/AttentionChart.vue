<template>
  <div class="card !p-0 overflow-hidden">
    <div class="flex items-center gap-3 px-6 py-4 border-b border-gray-100">
      <h2 class="panel-title">专注度时序曲线</h2>
      <span class="ml-auto text-xs text-gray-400">近 120 帧 · 全班平均</span>
    </div>
    <div class="p-6">
      <v-chart :option="option" autoresize style="height:260px" />
    </div>
  </div>
</template>

<script setup>
import { computed } from 'vue'
import { use } from 'echarts/core'
import { LineChart } from 'echarts/charts'
import {
  GridComponent, TooltipComponent, MarkLineComponent
} from 'echarts/components'
import { CanvasRenderer } from 'echarts/renderers'
import VChart from 'vue-echarts'
import { store } from '../data/store'

use([LineChart, GridComponent, TooltipComponent, MarkLineComponent, CanvasRenderer])
const option = computed(() => {
  const data = store.history.map(d => d.v)
  return {
    grid: { left: 44, right: 20, top: 24, bottom: 32 },
    tooltip: {
      trigger: 'axis',
      valueFormatter: v => (v == null ? '-' : Number(v).toFixed(3))
    },
    xAxis: {
      type: 'category',
      data: store.history.map(d => d.t.toFixed(1)),
      axisLabel: { color: '#94a3b8', fontSize: 11 },
      axisLine: { lineStyle: { color: '#e2e8f0' } }
    },
    yAxis: {
      type: 'value', min: 0, max: 1,
      axisLabel: { color: '#94a3b8', fontSize: 11, formatter: v => v.toFixed(2) },
      splitLine: { lineStyle: { color: '#f1f5f9' } }
    },
    series: [{
      name: '专注度',
      type: 'line',
      smooth: 0.35,
      showSymbol: false,
      data,
      lineStyle: { width: 2.6, color: '#0284c7' },
      itemStyle: { color: '#7c3aed' },
      areaStyle: {
        color: {
          type: 'linear', x: 0, y: 0, x2: 0, y2: 1,
          colorStops: [
            { offset: 0, color: 'rgba(2,132,199,0.28)' },
            { offset: 1, color: 'rgba(2,132,199,0.01)' }
          ]
        }
      },
      markLine: {
        silent: true,
        symbol: 'none',
        label: { formatter: '合格线 0.45', color: '#94a3b8', fontSize: 11 },
        lineStyle: { color: '#f59e0b', type: 'dashed', width: 1.4 },
        data: [{ yAxis: 0.45 }]
      }
    }]
  }
})
</script>
