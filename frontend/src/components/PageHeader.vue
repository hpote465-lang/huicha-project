<template>
  <div class="flex flex-wrap items-end gap-4">
    <div>
      <h1 class="text-3xl font-bold text-gray-900">{{ title }}</h1>
      <p class="text-sm text-gray-500 mt-1">{{ subtitle }}</p>
    </div>
    <div class="flex-1"></div>
    <div class="flex items-center gap-3">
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
