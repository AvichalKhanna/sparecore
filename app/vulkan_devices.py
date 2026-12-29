"""The graphics cards Vulkan reports, as JSON: [{'name', 'id', 'vendor', 'integrated', 'total', 'free'}], bytes.

profiler.py runs this as a program of its own, because asking loads every graphics driver of the computer: a driver that
crashes or hangs then takes only this down. 'id' (vendor:device) is the engine's COLI_VK_DEV: a card's number would not
do, as Windows orders the cards differently for different programs. Standard library only.
"""
import ctypes
import json
import os
import struct
import sys
from ctypes import byref, c_char_p, c_uint32, c_void_p

INTEGRATED, DISCRETE = 1, 2   # VkPhysicalDeviceType; the others are virtual cards and processors
DEVICE_LOCAL = 1              # VkMemoryHeapFlagBits


class AppInfo(ctypes.Structure):
    _fields_ = [("type", c_uint32), ("next", c_void_p), ("app", c_char_p), ("app_version", c_uint32),
                ("engine", c_char_p), ("engine_version", c_uint32), ("api", c_uint32)]


class InstanceInfo(ctypes.Structure):
    _fields_ = [("type", c_uint32), ("next", c_void_p), ("flags", c_uint32), ("app", ctypes.POINTER(AppInfo)),
                ("layers", c_uint32), ("layer_names", c_void_p), ("extensions", c_uint32), ("extension_names", c_void_p)]


class Budget(ctypes.Structure):   # VkPhysicalDeviceMemoryBudgetPropertiesEXT
    _fields_ = [("type", c_uint32), ("next", c_void_p), ("budget", ctypes.c_uint64 * 16), ("usage", ctypes.c_uint64 * 16)]


class Memory2(ctypes.Structure):  # VkPhysicalDeviceMemoryProperties2
    _fields_ = [("type", c_uint32), ("next", c_void_p), ("raw", ctypes.c_uint64 * 65)]


def devices():
    vk = ctypes.WinDLL("vulkan-1.dll") if os.name == "nt" else ctypes.CDLL("libvulkan.so.1")
    app = AppInfo(type=0, api=(1 << 22) | (2 << 12))   # Vulkan 1.2, what the engine asks for
    instance = c_void_p()
    if vk.vkCreateInstance(byref(InstanceInfo(type=1, app=ctypes.pointer(app))), None, byref(instance)):
        return []
    count = c_uint32()
    vk.vkEnumeratePhysicalDevices(instance, byref(count), None)
    handles = (c_void_p * max(count.value, 1))()
    vk.vkEnumeratePhysicalDevices(instance, byref(count), handles)
    found = []
    for index in range(count.value):
        device, raw = c_void_p(handles[index]), ctypes.create_string_buffer(4096)   # VkPhysicalDeviceProperties: 824 bytes
        vk.vkGetPhysicalDeviceProperties(device, raw)
        api, _, vendor, model, kind = struct.unpack_from("<5I", raw.raw)
        if kind not in (INTEGRATED, DISCRETE) or api < (1 << 22) | (1 << 12):
            continue
        budget = Budget(type=1000237000)
        memory = Memory2(type=1000059006, next=ctypes.addressof(budget))
        vk.vkGetPhysicalDeviceMemoryProperties2(device, byref(memory))
        heaps = struct.unpack_from("<I", bytes(memory.raw), 260)[0]
        total = free = 0
        for h in range(min(heaps, 16)):
            size, flags = struct.unpack_from("<QI", bytes(memory.raw), 264 + 16 * h)
            if flags & DEVICE_LOCAL and size > total:
                total = size   # without VK_EXT_memory_budget the budget stays 0: all of it is taken as free
                free = max(0, budget.budget[h] - budget.usage[h]) if budget.budget[h] else size
        found.append({"name": raw.raw[20:276].split(b"\0")[0].decode("utf-8", "replace"), "id": f"{vendor:04x}:{model:04x}", "vendor": vendor,
                      "integrated": kind == INTEGRATED, "total": total, "free": free})
    vk.vkDestroyInstance(instance, None)
    return found


if __name__ == "__main__":
    try:
        print(json.dumps(devices()))
    except (OSError, AttributeError):   # no Vulkan on this computer, or one too old
        print("[]")
    sys.stdout.flush()
