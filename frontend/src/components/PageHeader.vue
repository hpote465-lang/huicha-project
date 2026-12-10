<template>
  <div class="flex flex-wrap items-end gap-4 pb-4 border-b border-line">
    <div class="min-w-0">
      <h1 class="font-kai text-[28px] leading-tight text-ink">{{ title }}</h1>
      <p v-if="subtitle" class="text-[13px] text-ink-2 mt-1.5 max-w-[72ch]">{{ subtitle }}</p>
    </div>
    <div class="flex-1"></div>
    <div class="flex items-center gap-2">
      <slot name="actions" />
    </div>
  </div>
</template>

<script setup>
defineProps({
  title: { type: String, required: true },
  subtitle: { type: String, default: '' }
})
</script>
