target_sources(
  sirius_objects
  PRIVATE block_host_rows.cpp
          cagra_join_index.cpp
          cagra_partitions.cpp
          cuvs_index_cache.cpp
          build_account.cpp
          device_rates.cpp
          distance_metric.cpp
          enn_top_k.cpp
          join_result_shaping.cpp
          kmeans_functions.cpp
          vector_join_binding.cpp
          vector_join_rewrite.cpp
          pinned_column.cpp
          vector_search.cpp
          vector_search_ann.cpp
          vector_search_enn.cpp)
