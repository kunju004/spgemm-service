#include "spgemm/sysinfo.hpp"

#include <fstream>
#include <string>
#include <thread>

#if defined(__linux__)
#include <sched.h>
#include <sys/resource.h>
#include <unistd.h>
#elif defined(__APPLE__)
#include <sys/resource.h>
#include <sys/sysctl.h>
#include <sys/types.h>
#endif

#ifndef SPGEMM_GIT_SHA
#define SPGEMM_GIT_SHA "unknown"
#endif
#ifndef SPGEMM_BUILD_TYPE
#define SPGEMM_BUILD_TYPE "unknown"
#endif

namespace spgemm {
namespace {
#if defined(__APPLE__)
std::string sysctl_string(const char* name) {
  std::size_t len = 0;
  if (sysctlbyname(name, nullptr, &len, nullptr, 0) != 0 || len == 0) return "unknown";
  std::string s(len, '\0');
  if (sysctlbyname(name, s.data(), &len, nullptr, 0) != 0) return "unknown";
  s.resize(len ? len - 1 : 0);
  return s;
}
#endif
}  // namespace

SystemInfo collect_system_info() {
  SystemInfo s;
  s.logical_cpus = std::thread::hardware_concurrency();
  s.git_sha = SPGEMM_GIT_SHA;
  s.build_type = SPGEMM_BUILD_TYPE;
#if defined(__clang__)
  s.compiler = std::string("clang ") + __clang_version__;
#elif defined(__GNUC__)
  s.compiler = std::string("gcc ") + __VERSION__;
#else
  s.compiler = "unknown";
#endif
#if defined(__linux__)
  s.os = "linux";
  s.cpu_model = "unknown";
  std::ifstream ci("/proc/cpuinfo");
  for (std::string line; std::getline(ci, line);) {
    if (line.rfind("model name", 0) == 0) {
      const auto c = line.find(':');
      if (c != std::string::npos) s.cpu_model = line.substr(c + 2);
      break;
    }
  }
  const long pages = sysconf(_SC_PHYS_PAGES), psz = sysconf(_SC_PAGESIZE);
  if (pages > 0 && psz > 0) s.memory_bytes = static_cast<std::uint64_t>(pages) * static_cast<std::uint64_t>(psz);
  s.thread_pinning_supported = true;
#elif defined(__APPLE__)
  s.os = "macos";
  s.cpu_model = sysctl_string("machdep.cpu.brand_string");
  std::uint64_t mem = 0;
  std::size_t len = sizeof(mem);
  if (sysctlbyname("hw.memsize", &mem, &len, nullptr, 0) == 0) s.memory_bytes = mem;
  s.thread_pinning_supported = false;
#else
  s.os = "unknown";
  s.cpu_model = "unknown";
#endif
  return s;
}

bool pin_current_thread_to_cpu(unsigned cpu) {
#if defined(__linux__)
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  return sched_setaffinity(0, sizeof(set), &set) == 0;  // pid 0 = calling thread
#else
  (void)cpu;
  return false;
#endif
}

std::uint64_t peak_rss_bytes() {
#if defined(__linux__) || defined(__APPLE__)
  struct rusage ru;
  if (getrusage(RUSAGE_SELF, &ru) != 0) return 0;
#if defined(__APPLE__)
  return static_cast<std::uint64_t>(ru.ru_maxrss);          // bytes
#else
  return static_cast<std::uint64_t>(ru.ru_maxrss) * 1024ULL;  // kilobytes
#endif
#else
  return 0;
#endif
}

}  // namespace spgemm

namespace spgemm {
std::uint64_t ns_since(std::chrono::steady_clock::time_point t0) noexcept {
  const auto d = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
  return d < 0 ? 0 : static_cast<std::uint64_t>(d);
}
}  // namespace spgemm
