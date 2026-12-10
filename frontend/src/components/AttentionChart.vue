<template>
  <section class="panel">
    <div class="panel-head">
      <h2 class="panel-title">专注度时序曲线</h2>
      <span class="panel-hint">近 120 帧 · 全班平均</span>
    </div>
    <div class="panel-body">
      <v-chart :option="option" autoresize style="height:240px" />
    </div>
  </section>
</template>

<script setup>
import { computed } from 'vue'
import { use } from 'echarts/core'
import { LineChart } from 'echarts/charts'
import { GridComponent, TooltipComponent, MarkLineComponent } from 'echarts/components'
import { CanvasRenderer } from 'echarts/renderers'
import VChart from 'vue-echarts'
import { store } from '../data/store'
import { CHART } from '../data/constants'

use([LineChart, GridComponent, TooltipComponent, MarkLineComponent, CanvasRenderer])

const option = computed(() => {
  const data = store.history.map(d => d.v)
  return {
    grid: { left: 40, right: 16, top: 18, bottom: 28 },
    tooltip: {
      trigger: 'axis',
      valueFormatter: v => (v == null ? '-' : Number(v).toFixed(3))
    },
    xAxis: {
      type: 'category',
      data: store.history.map(d => d.t.toFixed(1)),
      axisLabel: { color: CHART.ink3, fontSize: 11 },
      axisLine: { lineStyle: { color: CHART.line } },
      axisTick: { show: false }
    },
    yAxis: {
      type: 'value', min: 0, max: 1,
      axisLabel: { color: CHART.ink3, fontSize: 11, formatter: v => v.toFixed(2) },
      splitLine: { lineStyle: { color: CHART.grid } }
    },
    series: [{
      name: '专注度',
      type: 'line',
      smooth: 0.35,
      showSymbol: false,
      data,
      lineStyle: { width: 2, color: CHART.series },
      itemStyle: { color: CHART.series },
      areaStyle: { color: CHART.seriesSoft },
      markLine: {
        silent: true,
        symbol: 'none',
        label: { formatter: '合格线 0.45', color: CHART.gate, fontSize: 11 },
        lineStyle: { color: CHART.gate, type: 'dashed', width: 1 },
        data: [{ yAxis: 0.45 }]
      }
    }]
  }
})
</script>
