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

#include "memory/out_of_memory.hpp"

#include <cudf/aggregation.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/sorting.hpp>
#include <cudf/strings/convert/convert_integers.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <raft/util/cuda_rt_essentials.hpp>

#include <rmm/error.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/memory_resource>

#include <catch.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

TEST_CASE("an allocation raft reports as failed counts as out of memory", "[out_of_memory]")
{
  using sirius::memory::is_out_of_memory;
  using sirius::memory::reporting_out_of_memory;
  auto const raft_failure = [](cudaError_t status) {
    return [status] {
      raft::check_cuda_error(status, "temporary");
      return 1;
    };
  };
  try {
    raft_failure(cudaErrorMemoryAllocation)();
    FAIL("no error");
  } catch (std::exception const& e) {
    INFO(e.what());
    CHECK(is_out_of_memory(e));
  }
  try {
    raft_failure(cudaErrorLaunchFailure)();
    FAIL("no error");
  } catch (std::exception const& e) {
    INFO(e.what());
    CHECK_FALSE(is_out_of_memory(e));
  }

  // What the pipeline retries on is rmm's type.
  CHECK_THROWS_AS(reporting_out_of_memory(raft_failure(cudaErrorMemoryAllocation)),
                  rmm::out_of_memory);
  CHECK_THROWS_AS(reporting_out_of_memory(raft_failure(cudaErrorLaunchFailure)), raft::cuda_error);
  CHECK_THROWS_AS(reporting_out_of_memory([]() -> int {
                    throw cudf::cuda_error("temporary", cudaErrorMemoryAllocation);
                  }),
                  rmm::out_of_memory);
  CHECK(reporting_out_of_memory(raft_failure(cudaSuccess)) == 1);
}

TEST_CASE("a libcudf temporary that does not fit counts as out of memory", "[out_of_memory]")
{
  using sirius::memory::is_out_of_memory;
  CHECK(is_out_of_memory(rmm::out_of_memory("allocation")));
  CHECK(is_out_of_memory(cudf::cuda_error("temporary", cudaErrorMemoryAllocation)));
  CHECK_FALSE(is_out_of_memory(cudf::cuda_error("launch", cudaErrorLaunchFailure)));
  CHECK_FALSE(is_out_of_memory(std::runtime_error("cudaErrorMemoryAllocation out of memory")));

  // libcudf calls with their temporaries limited to fewer bytes than they take, down to none:
  // whichever of them is refused, and as whichever type that comes out.
  auto const stream = cudf::get_default_stream();
  rmm::mr::cuda_memory_resource device;
  rmm::device_async_resource_ref const upstream{device};
  constexpr cudf::size_type rows = 1000000;
  auto const numbers             = cudf::sequence(rows, cudf::numeric_scalar<std::int32_t>(0));
  auto const strings             = cudf::strings::from_integers(numbers->view());
  std::vector<std::function<bool()>> const calls{
    [&] {
      return cudf::gather(cudf::table_view{{strings->view()}},
                          numbers->view(),
                          cudf::out_of_bounds_policy::DONT_CHECK,
                          stream,
                          upstream)
               ->num_rows() == rows;
    },
    [&] {
      return cudf::reduce(numbers->view(),
                          *cudf::make_max_aggregation<cudf::reduce_aggregation>(),
                          numbers->type(),
                          stream,
                          upstream)
        ->is_valid(stream);
    },
    [&] {
      return cudf::sorted_order(cudf::table_view{{numbers->view()}}, {}, {}, stream, upstream)
               ->size() == rows;
    }};
  int refused = 0, as_cuda_error = 0;
  for (auto const& call : calls) {
    for (std::size_t limit = 0; limit <= (std::size_t{64} << 20); limit = limit * 2 + 256) {
      auto previous = cudf::set_current_device_resource(
        rmm::mr::limiting_resource_adaptor{::cuda::mr::any_device_resource{device}, limit});
      try {
        std::ignore = call();
      } catch (std::exception const& e) {
        INFO("limit " << limit << ": " << e.what());
        ++refused;
        as_cuda_error += dynamic_cast<cudf::cuda_error const*>(&e) != nullptr;
        CHECK(is_out_of_memory(e));
      }
      std::ignore = cudf::set_current_device_resource(std::move(previous));
    }
    CHECK(call());
  }
  CHECK(refused > 0);
  CHECK(as_cuda_error > 0);
}
