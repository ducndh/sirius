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
#include "data/data_batch_utils.hpp"
#include "data/sirius_converter_registry.hpp"
#include "memory/sirius_memory_reservation_manager.hpp"
#include "utils/thread_start_fault.hpp"
#include "utils/utils.hpp"
#include "vss/sirius_physical_vector_join_stream.hpp"
#include "vss/vector_join_materialized_side.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/filling.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/default_stream.hpp>

#include <rmm/cuda_stream.hpp>

#include <catch.hpp>
#include <cucascade/data/data_batch.hpp>
#include <cucascade/data/data_repository.hpp>
#include <cucascade/data/disk_data_representation.hpp>
#include <cucascade/memory/reservation_manager_configurator.hpp>
#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr std::int32_t kRows = 20000;
constexpr std::int32_t kDim  = 32;

/// A device, a host and a disk space, the last under a directory of its own.
struct spaces_with_disk {
  std::filesystem::path dir;
  std::unique_ptr<sirius::memory::sirius_memory_reservation_manager> manager;

  spaces_with_disk()
    : dir(std::filesystem::temp_directory_path() /
          ("sirius_spilled_rows_" + std::to_string(::getpid())))
  {
    sirius::converter_registry::reset_for_testing();
    std::filesystem::create_directories(dir);
    cucascade::memory::reservation_manager_configurator builder;
    builder.set_number_of_gpus(1)
      .set_gpu_usage_limit(std::size_t{1} << 30)
      .set_reservation_fraction_per_gpu(0.75)
      .set_per_numa_region_capacity(std::size_t{1} << 30)
      .use_gpu_id_as_host_id()
      .set_reservation_fraction_per_numa_region(0.75)
      .set_disk_mounting_point(0, std::size_t{4} << 30, dir.string());
    manager = std::make_unique<sirius::memory::sirius_memory_reservation_manager>(builder.build());
    sirius::converter_registry::initialize();
  }
  spaces_with_disk(spaces_with_disk const&)            = delete;
  spaces_with_disk& operator=(spaces_with_disk const&) = delete;
  ~spaces_with_disk()
  {
    manager.reset();
    std::filesystem::remove_all(dir);
  }

  [[nodiscard]] cucascade::memory::memory_space* space(cucascade::memory::Tier tier) const
  {
    auto const spaces = manager->get_memory_spaces_for_tier(tier);
    REQUIRE_FALSE(spaces.empty());
    return const_cast<cucascade::memory::memory_space*>(spaces.front());
  }
};

/// kRows vectors of kDim values, value j of row i being i * kDim + j.
std::unique_ptr<cudf::table> vector_rows(::cuda::stream_ref stream,
                                         rmm::device_async_resource_ref mr)
{
  auto offsets = cudf::sequence(kRows + 1,
                                cudf::numeric_scalar<std::int32_t>(0, true, stream),
                                cudf::numeric_scalar<std::int32_t>(kDim, true, stream),
                                stream,
                                mr);
  auto values  = cudf::sequence(kRows * kDim,
                               cudf::numeric_scalar<float>(0.f, true, stream),
                               cudf::numeric_scalar<float>(1.f, true, stream),
                               stream,
                               mr);
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(
    cudf::make_lists_column(kRows,
                            std::move(offsets),
                            std::move(values),
                            0,
                            cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED)));
  return std::make_unique<cudf::table>(std::move(columns));
}

}  // namespace

TEST_CASE("single rows of a spilled batch are read with as many threads as can be started",
          "[vss][vector_join][spilled_rows]")
{
  spaces_with_disk spaces;
  auto* const gpu  = spaces.space(cucascade::memory::Tier::GPU);
  auto* const disk = spaces.space(cucascade::memory::Tier::DISK);
  rmm::cuda_stream const stream;
  auto const mr = gpu->get_default_allocator();

  cucascade::shared_data_repository repo;
  auto batch = sirius::make_data_batch(
    vector_rows(stream, mr), *gpu, stream, sirius::telemetry::batch_telemetry_info{});
  {
    auto writable = batch->to_mutable();
    writable.convert_to<cucascade::disk_data_representation>(
      sirius::converter_registry::get(), disk, stream);
  }
  REQUIRE(batch->to_read_only().get_current_tier() == cucascade::memory::Tier::DISK);
  repo.add_data_batch(batch);
  sirius::vss::materialized_side_buffer side;
  side.ensure_snapshot(repo);
  auto const source = sirius::op::make_materialized_chunk_source(
    side, 0, kDim, sirius::telemetry::batch_telemetry_info{});
  REQUIRE(source->num_chunks() == 1);

  // Rows too far apart to share a read: 2,000 reads, over 30 threads' worth.
  std::vector<sirius::op::vector_chunk_source::chunk_row> rows;
  for (std::int32_t row = 3; row < kRows; row += 10) {
    rows.push_back({0, row});
  }
  auto const read = [&] {
    std::vector<float> out(rows.size() * kDim, -1.f);
    source->read_rows(0, rows, out.data(), stream, mr);
    std::size_t wrong = 0;
    for (std::size_t i = 0; i < rows.size(); ++i) {
      for (std::int32_t j = 0; j < kDim; ++j) {
        wrong +=
          out[i * kDim + static_cast<std::size_t>(j)] != static_cast<float>(rows[i].row * kDim + j);
      }
    }
    return wrong;
  };
  CHECK(read() == 0);
  for (std::size_t const started : {std::size_t{0}, std::size_t{3}}) {
    INFO(started << " threads can be started");
    sirius::test::scoped_thread_start_fault const fault(started);
    CHECK(read() == 0);
    CHECK(fault.refused() > 0);
  }
}
