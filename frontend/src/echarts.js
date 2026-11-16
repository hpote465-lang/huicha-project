/**
 * echarts.js —— 按需注册 ECharts 模块（只注册用到的，避免整包引入）
 */
import { use } from 'echarts/core'
import { LineChart, BarChart, PieChart, ScatterChart, GaugeChart } from 'echarts/charts'
import {
  GridComponent, TooltipComponent, LegendComponent, MarkLineComponent,
  TitleComponent, DataZoomComponent, VisualMapComponent
} from 'echarts/components'
import { CanvasRenderer } from 'echarts/renderers'

use([
  LineChart, BarChart, PieChart, ScatterChart, GaugeChart,
  GridComponent, TooltipComponent, LegendComponent, MarkLineComponent,
  TitleComponent, DataZoomComponent, VisualMapComponent,
  CanvasRenderer
])

export { default as VChart } from 'vue-echarts'
