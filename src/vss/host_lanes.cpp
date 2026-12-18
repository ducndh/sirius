/*
 * Copyright 2026, Sirius Contributors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "vss/host_lanes.hpp"

#include <sched.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>

namespace sirius::vss {
namespace {

/// The tightest CPU quota on the cgroup path @p path under @p mount and its parents, read by
/// @p read_level; 0 when none is set.
template <typename Read>
double tightest_quota(std::string const& mount, std::string path, Read const& read_level)
{
  double best     = 0.0;
  auto const take = [&](double cpus) {
    if (cpus > 0.0 && (best == 0.0 || cpus < best)) { best = cpus; }
  };
  for (;;) {
    take(read_level(mount + path));
    if (path.empty() || path == "/") { break; }
    auto const cut = path.find_last_of('/');
    path           = cut == std::string::npos || cut == 0 ? std::string{"/"} : path.substr(0, cut);
  }
  take(read_level(mount));
  return best;
}

double cgroup2_cpus(std::string const& dir)
{
  double cpus = 0.0;
  if (std::FILE* f = std::fopen((dir + "/cpu.max").c_str(), "r")) {
    char quota[64]   = {};
    long long period = 0;
    if (std::fscanf(f, "%63s %lld", quota, &period) == 2 && std::string_view{quota} != "max" &&
        period > 0) {
      auto const q = std::atoll(quota);
      if (q > 0) { cpus = static_cast<double>(q) / static_cast<double>(period); }
    }
    std::fclose(f);
  }
  return cpus;
}

double cgroup1_cpus(std::string const& dir)
{
  long long quota = 0, period = 0;
  if (std::FILE* f = std::fopen((dir + "/cpu.cfs_quota_us").c_str(), "r")) {
    if (std::fscanf(f, "%lld", &quota) != 1) { quota = 0; }
    std::fclose(f);
  }
  if (std::FILE* f = std::fopen((dir + "/cpu.cfs_period_us").c_str(), "r")) {
    if (std::fscanf(f, "%lld", &period) != 1) { period = 0; }
    std::fclose(f);
  }
  return quota > 0 && period > 0 ? static_cast<double>(quota) / static_cast<double>(period) : 0.0;
}

std::size_t count_usable_cpus()
{
  std::size_t cpus = std::max(1u, std::thread::hardware_concurrency());
  cpu_set_t set;
  CPU_ZERO(&set);
  if (sched_getaffinity(0, sizeof(set), &set) == 0) {
    cpus = std::min<std::size_t>(cpus, static_cast<std::size_t>(std::max(1, CPU_COUNT(&set))));
  }
  if (std::FILE* f = std::fopen("/proc/self/cgroup", "r")) {
    char line[4096];
    while (std::fgets(line, sizeof(line), f) != nullptr) {
      std::string_view entry{line};
      while (!entry.empty() && (entry.back() == '\n' || entry.back() == '\r')) {
        entry.remove_suffix(1);
      }
      auto const first  = entry.find(':');
      auto const second = first == std::string_view::npos ? first : entry.find(':', first + 1);
      if (second == std::string_view::npos) { continue; }
      auto const controllers = entry.substr(first + 1, second - first - 1);
      std::string const path{entry.substr(second + 1)};
      double quota = 0.0;
      if (controllers.empty()) {
        quota = tightest_quota("/sys/fs/cgroup", path, cgroup2_cpus);
      } else if (controllers.find("cpu") != std::string_view::npos) {
        // The v1 controller is mounted as cpu or as cpu,cpuacct (often both, one a link).
        for (auto const* mount : {"/sys/fs/cgroup/cpu", "/sys/fs/cgroup/cpu,cpuacct"}) {
          auto const q = tightest_quota(mount, path, cgroup1_cpus);
          if (q > 0.0 && (quota == 0.0 || q < quota)) { quota = q; }
        }
      }
      if (quota > 0.0) {
        cpus =
          std::min<std::size_t>(cpus, static_cast<std::size_t>(std::max(1.0, std::ceil(quota))));
      }
    }
    std::fclose(f);
  }
  return cpus;
}

}  // namespace

std::size_t usable_cpus()
{
  static std::size_t const cpus = count_usable_cpus();
  return cpus;
}

}  // namespace sirius::vss
