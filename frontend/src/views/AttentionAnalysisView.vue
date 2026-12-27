<template>
  <div class="space-y-6">
    <PageHeader title="注意力分析" subtitle="几何指标与分散事件追溯；当前阈值未完成本教室标定，不作为考核依据">
      <template #actions>
        <select v-model="eventFilter" class="field !w-auto">
          <option value="all">全部事件</option>
          <option value="gaze">视线偏移</option>
          <option value="low">持续低专注度</option>
        </select>
        <button class="btn btn-line" @click="exportCsv">
          <el-icon><Download /></el-icon>导出事件
        </button>
      </template>
    </PageHeader>

    <div class="stat-row grid-cols-2 lg:grid-cols-4">
      <div v-for="s in summary" :key="s.label" class="stat">
        <div class="stat-label">{{ s.label }}</div>
        <div class="stat-value">{{ s.value }}<span class="stat-unit">{{ s.unit }}</span></div>
        <div class="stat-note">{{ s.hint }}</div>
      </div>
    </div>

    <div class="grid gap-6 lg:grid-cols-2">
      <section class="panel">
        <div class="panel-head">
          <h2 class="panel-title">专注度分布</h2>
          <span class="panel-hint">按学生逐帧统计 · 横轴为分值区间</span>
        </div>
        <div class="panel-body">
          <v-chart :option="histOption" autoresize style="height:260px" />
        </div>
      </section>

      <section class="panel">
        <div class="panel-head">
          <h2 class="panel-title">专注度等级构成</h2>
          <span class="panel-hint">优 / 良 / 中 / 差</span>
        </div>
        <div class="panel-body">
          <v-chart :option="pieOption" autoresize style="height:260px" />
        </div>
      </section>
    </div>

    <section class="panel">
      <div class="panel-head">
        <h2 class="panel-title">注意力分散高发对象</h2>
        <span class="panel-hint">按事件累计次数排序</span>
      </div>
      <div class="panel-body">
        <p v-if="!topPersons.length" class="text-[13px] text-ink-3">当前会话没有记录到分散事件。</p>
        <div v-else class="grid gap-x-8 gap-y-3 sm:grid-cols-2">
          <div v-for="p in topPersons" :key="p.name" class="grid items-center gap-3"
               style="grid-template-columns:96px 1fr 56px">
            <span class="num text-[13px] text-ink truncate">{{ p.name }}</span>
            <span class="bar-track">
              <span class="bar-fill" :style="{ width: p.pct + '%', background: CHART.alert }"></span>
            </span>
            <span class="text-right text-[12px] text-ink-2 num">{{ p.count }} 次</span>
          </div>
        </div>
      </div>
    </section>

    <section class="panel">
      <div class="panel-head">
        <h2 class="panel-title">注意力分散事件明细</h2>
        <span class="tag">{{ filtered.length }} 条</span>
        <span class="panel-hint">证据值：视线偏移为偏转角（°），持续低专注度为专注度分值</span>
      </div>

      <div v-if="!filtered.length" class="panel-body py-12 text-center">
        <div class="text-[14px] text-ink-2">当前筛选条件下没有事件</div>
        <div class="text-[12px] text-ink-3 mt-1">课堂秩序良好，继续保持</div>
      </div>

      <div v-else class="overflow-x-auto">
        <div class="min-w-[760px]">
          <div class="tbl-head" style="grid-template-columns:90px 1.2fr 150px 120px 1fr">
            <span>时刻</span><span>目标</span><span>事件类型</span><span>证据值</span><span>说明</span>
          </div>
          <div v-for="(e, i) in filtered" :key="i" class="tbl-row"
               style="grid-template-columns:90px 1.2fr 150px 120px 1fr">
            <span class="num text-[12px] text-ink-2">{{ e.t }}</span>
            <span class="num font-medium text-ink">{{ e.track_id }}</span>
            <span><span class="tag" :class="e.source === 'gaze' ? 'tag-warn' : 'tag-alert'">{{ e.label }}</span></span>
            <span class="num text-[12px] text-ink">{{ e.value }}</span>
            <span class="text-[12px] text-ink-2">{{ explain(e) }}</span>
          </div>
        </div>
      </div>
    </section>
  </div>
</template>

<script setup>
import { computed, ref } from 'vue'
import { Download } from '@element-plus/icons-vue'
import { VChart } from '../echarts'
import PageHeader from '../components/PageHeader.vue'
import { store, avgAttention } from '../data/store'
import { LEVELS, CHART } from '../data/constants'
import { config } from '../data/config'

const eventFilter = ref('all')

const filtered = computed(() =>
  (store.events || []).filter(e => eventFilter.value === 'all' || e.source === eventFilter.value))

const explain = e => e.source === 'gaze'
  ? '头部视线偏转角超过标定门限，注意力转向讲台之外'
  : '专注度综合分连续低于门限并累计超时长'

const summary = computed(() => {
  const ps = store.people.filter(p => p.present)
  const avg = avgAttention.value
  const lv = avg > 0.72 ? 0 : avg > 0.45 ? 1 : avg > 0.28 ? 2 : 3
  const gaze = filtered.value.filter(e => e.source === 'gaze').length
  const low = filtered.value.filter(e => e.source === 'low').length
  const passRate = ps.length
    ? ps.filter(p => p.attention >= config.attentionGate).length / ps.length
    : 0
  return [
    { label: '全班平均专注度', value: (avg * 100).toFixed(1), unit: '分', hint: `当前等级「${LEVELS[lv].name}」` },
    { label: '视线偏移事件', value: gaze, unit: '次', hint: '第一路判定：视线偏转角超门限' },
    { label: '持续低专注度事件', value: low, unit: '次', hint: '第二路判定：综合分连续低于门限' },
    { label: '专注度达标率', value: (passRate * 100).toFixed(1), unit: '%', hint: `综合分 ≥ ${config.attentionGate} 的学生占比` }
  ]
})

/** 直方图：按 0.1 分箱统计全班学生当前专注度，柱色即该区间所属等级 */
const histOption = computed(() => {
  const bins = new Array(10).fill(0)
  store.people.filter(p => p.present).forEach(p => {
    const i = Math.min(9, Math.floor(p.attention * 10))
    bins[i]++
  })
  const labels = bins.map((_, i) => `${(i * 0.1).toFixed(1)}`)
  return {
    grid: { left: 40, right: 16, top: 22, bottom: 30 },
    tooltip: {
      trigger: 'axis',
      formatter: p => `专注度 ${p[0].axisValue} ~ ${(Number(p[0].axisValue) + 0.1).toFixed(1)}<br/>${p[0].value} 人`
    },
    xAxis: {
      type: 'category', data: labels,
      axisLabel: { color: CHART.ink3, fontSize: 11 },
      axisLine: { lineStyle: { color: CHART.line } },
      axisTick: { show: false }
    },
    yAxis: {
      type: 'value', name: '人数',
      nameTextStyle: { color: CHART.ink3, fontSize: 11 },
      axisLabel: { color: CHART.ink3, fontSize: 11 },
      splitLine: { lineStyle: { color: CHART.grid } }
    },
    series: [{
      type: 'bar', barWidth: '62%',
      data: bins.map((v, i) => ({
        value: v,
        itemStyle: {
          borderRadius: [2, 2, 0, 0],
          color: i >= 7 ? LEVELS[0].color : i >= 4 ? LEVELS[1].color : i >= 2 ? LEVELS[2].color : LEVELS[3].color
        }
      })),
      label: { show: true, position: 'top', fontSize: 11, color: CHART.ink3 }
    }]
  }
})

const pieOption = computed(() => {
  const ps = store.people.filter(p => p.present)
  const c = [0, 0, 0, 0]
  ps.forEach(p => {
    const a = p.attention
    c[a > 0.72 ? 0 : a > 0.45 ? 1 : a > 0.28 ? 2 : 3]++
  })
  return {
    tooltip: { trigger: 'item', formatter: '{b}：{c} 人（{d}%）' },
    legend: { bottom: 0, textStyle: { fontSize: 12, color: CHART.ink2 }, itemWidth: 10, itemHeight: 10 },
    color: LEVELS.map(l => l.color),
    series: [{
      type: 'pie', radius: ['48%', '72%'], center: ['50%', '44%'],
      avoidLabelOverlap: true,
      itemStyle: { borderColor: '#FFFFFF', borderWidth: 2 },
      label: { show: false },
      data: LEVELS.map((l, i) => ({ name: l.name, value: c[i] }))
    }]
  }
})

const topPersons = computed(() => {
  const m = {}
  ;(store.events || []).forEach(e => { m[e.track_id] = (m[e.track_id] || 0) + 1 })
  const arr = Object.entries(m).map(([name, count]) => ({ name, count }))
  const max = Math.max(1, ...arr.map(a => a.count))
  return arr.sort((a, b) => b.count - a.count).slice(0, 8)
    .map(a => ({ ...a, pct: a.count / max * 100 }))
})

function exportCsv () {
  const head = '时刻,临时轨迹,事件类型,证据值\n'
  const rows = filtered.value.map(e => [e.t, e.track_id, e.label, e.value].join(',')).join('\n')
  const blob = new Blob(['﻿' + head + rows], { type: 'text/csv;charset=utf-8' })
  const a = document.createElement('a')
  a.href = URL.createObjectURL(blob)
  a.download = '慧察_注意力分散事件.csv'
  a.click()
}
</script>
