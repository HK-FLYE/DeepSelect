#include <acl/acl.h>
#include "structs.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <fstream>
#include <sstream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

void LaunchMain(const TopkSelectArgs &, bool);
void LaunchPatch(const TopkSelectArgs &, bool);

void Check(aclError code) { if (code != ACL_SUCCESS) throw std::runtime_error("ACL " + std::to_string(code)); }
class Buffer {
public:
    explicit Buffer(size_t size) : bytes(size) { Check(aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST)); }
    ~Buffer() { aclrtFree(ptr); }
    void Write(const void *p) { Check(aclrtMemcpy(ptr, bytes, p, bytes, ACL_MEMCPY_HOST_TO_DEVICE)); }
    void Read(void *p) { Check(aclrtMemcpy(p, bytes, ptr, bytes, ACL_MEMCPY_DEVICE_TO_HOST)); }
    void *ptr = nullptr;
    size_t bytes;
};
uint32_t Hash(uint32_t v) { v ^= v >> 16; v *= 0x7feb352dU; v ^= v >> 15; v *= 0x846ca68bU; return v ^ (v >> 16); }
float Score(uint32_t col, uint32_t row, uint32_t history, const std::string &pattern, uint32_t seed) {
    uint32_t bits = Hash(col + row * 134775813U + seed);
    if (pattern == "equal") return 1.0f;
    if (pattern == "bimodal") return (bits & 1U ? 32.0f : -32.0f) + float(bits % 257U) / 1024.0f;
    if (pattern == "tailspike") return col >= history - history / 32U
        ? 100.0f + float(bits % 1024U) / 1024.0f : -float(bits % 65536U) / 1024.0f;
    if (pattern == "ascending") return static_cast<float>(col);
    if (pattern == "descending") return static_cast<float>(history - col);
    if (pattern == "negative") return -1.0f - float(bits % 10000019U) / 50001.0f;
    if (pattern == "signedzero") return col % 2 ? -0.0f : 0.0f;
    if (pattern == "narrow") return 1.0f + float(bits % 1024U) / 4194304.0f;
    if (pattern == "nan" && col % 7919U == 0) return std::bit_cast<float>(0x7fc12345U);
    if (pattern == "infinity") {
        if (col % 17U == 0) return std::numeric_limits<float>::infinity();
        if (col % 23U == 0) return -std::numeric_limits<float>::infinity();
    }
    return float(int32_t(bits % 10000019U) - 5000009) / 50001.0f;
}
struct Oracle { std::vector<float> values; std::vector<int32_t> stable_ids; bool nan = false; };
Oracle CpuTopK(const float *score, uint32_t valid, uint32_t k) {
    Oracle out;
    for (uint32_t i = 0; i < valid; ++i) if (std::isnan(score[i])) { out.nan = true; return out; }
    std::vector<uint32_t> order(valid);
    std::iota(order.begin(), order.end(), 0U);
    auto less = [&](uint32_t a, uint32_t b) {
        if (score[a] != score[b]) return score[a] > score[b];
        return a < b;
    };
    uint32_t count = std::min(valid, k);
    if (count < valid) std::nth_element(order.begin(), order.begin() + count, order.end(), less);
    order.resize(count);
    for (auto id : order) { out.values.push_back(score[id]); out.stable_ids.push_back(int32_t(id)); }
    std::sort(out.values.begin(), out.values.end(), std::greater<float>());
    std::sort(out.stable_ids.begin(), out.stable_ids.end());
    out.stable_ids.resize(k, -1);
    return out;
}
struct Errors { uint32_t rank = 0, structure = 0, nan = 0, value = 0, stable_ties = 0; int first_row = -1; };
Errors Validate(const std::vector<float> &scores, uint32_t pitch, const std::vector<int32_t> &ends,
                uint32_t k, uint32_t output_pitch, const std::vector<Oracle> &gold,
                const std::vector<int32_t> &ids, const std::vector<float> &values, bool return_values) {
    Errors errors;
    for (uint32_t row = 0; row < ends.size(); ++row) {
        const auto *got = ids.data() + size_t(row) * output_pitch;
        const auto *val = values.data() + size_t(row) * output_pitch;
        if (gold[row].nan) {
            bool bad = !std::all_of(got, got + k, [](int32_t x) { return x == 0x3f3f3f3f; });
            errors.nan += bad;
            if (bad && errors.first_row < 0) errors.first_row = int(row);
            continue;
        }
        std::vector<float> selected;
        bool bad_structure = false, bad_value = false;
        const uint32_t keep = std::min(uint32_t(ends[row]), k);
        for (uint32_t i = 0; i < k; ++i) {
            if (i >= keep) {
                bad_structure |= got[i] != -1;
                if (return_values) bad_value |= val[i] != -std::numeric_limits<float>::infinity();
            } else if (got[i] < 0 || uint32_t(got[i]) >= uint32_t(ends[row])) {
                bad_structure = true;
            } else {
                bad_structure |= i > 0 && got[i] <= got[i - 1];
                const float source = scores[size_t(row) * pitch + got[i]];
                selected.push_back(source);
                if (return_values) bad_value |= std::bit_cast<uint32_t>(source) != std::bit_cast<uint32_t>(val[i]);
            }
        }
        std::sort(selected.begin(), selected.end(), std::greater<float>());
        bool bad_rank = selected != gold[row].values;
        errors.rank += bad_rank;
        errors.structure += bad_structure;
        errors.value += bad_value;
        bool stable_diff = !std::equal(got, got + k, gold[row].stable_ids.begin());
        errors.stable_ties += stable_diff && !bad_rank && !bad_structure;
        if ((bad_rank || bad_structure || bad_value) && errors.first_row < 0) errors.first_row = int(row);
    }
    return errors;
}

struct Case {
    uint32_t id, rows, history, k;
    std::string layout, pattern;
    bool return_values;
    uint32_t seed, shard;
};

Case ParseCase(std::string line)
{
    std::replace(line.begin(), line.end(), ',', ' ');
    std::istringstream stream(line);
    Case test;
    if (!(stream >> test.id >> test.rows >> test.history >> test.k >> test.layout >> test.pattern >>
          test.return_values >> test.seed >> test.shard))
        throw std::runtime_error("Invalid case: " + line);
    return test;
}

uint32_t VisibleLength(const Case &test, uint32_t row)
{
    if (test.layout == "uniform" || test.rows == 1) return test.history;
    if (test.layout == "causal") {
        const uint32_t first = test.history / 3U;
        return first + uint32_t(uint64_t(test.history - first) * row / (test.rows - 1U));
    }
    switch (row % 8U) {
        case 0: return 0;
        case 1: return std::min(test.history, test.k - 1U);
        case 2: return std::min(test.history, test.k);
        case 3: return std::min(test.history, test.k + 1U);
        case 4: return test.history / 4U;
        case 5: return test.history / 2U;
        default: return test.history - row % std::min(test.history, 127U);
    }
}

void RunCase(const Case &test, int card, aclrtStream stream, aclrtEvent start, aclrtEvent stop)
{
    const auto &[id, rows, history, k, layout, pattern, return_values, seed, shard] = test;
    const uint32_t pitch = (history + 7U) / 8U * 8U;
    const uint32_t output_pitch = (k + 7U) / 8U * 8U;
    std::vector<float> scores(size_t(rows) * pitch);
    std::vector<int32_t> ends(rows);
    std::vector<Oracle> gold;
    gold.reserve(rows);
    uint32_t eligible = 0;
    for (uint32_t row = 0; row < rows; ++row) {
        auto *data = scores.data() + size_t(row) * pitch;
        for (uint32_t col = 0; col < history; ++col)
            data[col] = Score(col, row, history, pattern, seed);
        const uint32_t visible = VisibleLength(test, row);
        ends[row] = static_cast<int32_t>(visible);
        eligible += !return_values && k <= 512U && visible > 4096U && visible <= 12288U;
        gold.push_back(CpuTopK(data, visible, k));
    }

    Buffer input(scores.size() * sizeof(float));
    Buffer end_buffer(ends.size() * sizeof(int32_t));
    std::vector<int32_t> ids(size_t(rows) * output_pitch);
    std::vector<float> values(ids.size());
    Buffer output(ids.size() * sizeof(int32_t));
    Buffer output_values(values.size() * sizeof(float));
    input.Write(scores.data());
    end_buffer.Write(ends.data());
    TopkSelectArgs args{};
    args.batch_size = rows;
    args.vocab_size = history;
    args.topk = k;
    args.input = input.ptr;
    args.output_index = output.ptr;
    args.output_value = return_values ? output_values.ptr : nullptr;
    args.end_ptr = layout == "uniform" ? nullptr : static_cast<int32_t *>(end_buffer.ptr);
    args.stride_input_batch = pitch;
    args.stride_output_index_batch = output_pitch;
    args.stride_output_value_batch = output_pitch;
    args.sorted_index = true;
    args.return_value = return_values;
    args.idx_oob_fill_value = -1;
    args.value_oob_fill_value = -std::numeric_limits<float>::infinity();
    args.abort_when_nan_found = false;
    args.stream = stream;

    constexpr auto launchers = std::array{LaunchMain, LaunchPatch};
    Errors errors[2];
    for (uint32_t arm = 0; arm < 2U; ++arm) {
        std::fill(ids.begin(), ids.end(), -777);
        output.Write(ids.data());
        if (return_values) {
            std::fill(values.begin(), values.end(), 137.0f);
            output_values.Write(values.data());
        }
        launchers[arm](args, false);
        Check(aclrtSynchronizeStream(stream));
        output.Read(ids.data());
        if (return_values) output_values.Read(values.data());
        errors[arm] = Validate(scores, pitch, ends, k, output_pitch, gold, ids, values, return_values);
    }

    const auto [min_end, max_end] = std::minmax_element(ends.begin(), ends.end());
    const uint64_t visible_sum = std::accumulate(ends.begin(), ends.end(), uint64_t(0));
    const uint32_t reps = rows > 256U ? 15U : 25U;
    for (uint32_t round = 0; round < 3U; ++round) {
        const uint32_t first = (round + id) % 2U;
        for (uint32_t arm : {first, 1U - first}) {
            for (uint32_t i = 0; i < 5U; ++i) launchers[arm](args, false);
            Check(aclrtSynchronizeStream(stream));
            std::vector<float> times;
            times.reserve(reps);
            for (uint32_t i = 0; i < reps; ++i) {
                Check(aclrtRecordEvent(start, stream));
                launchers[arm](args, false);
                Check(aclrtRecordEvent(stop, stream));
                Check(aclrtSynchronizeEvent(stop));
                float ms;
                Check(aclrtEventElapsedTime(&ms, start, stop));
                times.push_back(ms * 1000.0f);
            }
            std::sort(times.begin(), times.end());
            const auto &e = errors[arm];
            std::cout << id << ',' << card << ',' << rows << ',' << history << ',' << k << ','
                      << layout << ',' << pattern << ',' << return_values << ',' << seed << ','
                      << *min_end << ',' << *max_end << ',' << visible_sum << ',' << eligible << ','
                      << (arm ? "candidate" : "baseline") << ',' << round + 1U << ','
                      << times[reps / 2U] << ',' << times[(reps * 95U + 99U) / 100U - 1U] << ','
                      << e.rank << ',' << e.structure << ',' << e.nan << ',' << e.value << ','
                      << e.stable_ties << ',' << e.first_row << std::endl;
        }
    }
}

int main(int argc, char **argv)
{
    if (argc != 4) return 2;
    uint32_t case_id = 0;
    try {
        const int card = std::stoi(argv[1]);
        const auto shard = std::stoul(argv[3]);
        std::ifstream manifest(argv[2]);
        std::string line;
        if (!std::getline(manifest, line)) throw std::runtime_error("Cannot read case manifest");
        Check(aclInit(nullptr));
        Check(aclrtSetDevice(card));
        aclrtStream stream;
        aclrtEvent start, stop;
        Check(aclrtCreateStream(&stream));
        Check(aclrtCreateEvent(&start));
        Check(aclrtCreateEvent(&stop));
        std::cout << "case,npu,q,history,top_k,layout,pattern,return_values,seed,visible_min,visible_max,visible_sum,"
                     "eligible_rows,arm,round,p50_us,p95_us,rank_error_rows,structure_error_rows,nan_error_rows,"
                     "value_error_rows,stable_tie_id_rows,first_error_row" << std::endl;
        while (std::getline(manifest, line)) {
            const Case test = ParseCase(line);
            if (test.shard != shard) continue;
            case_id = test.id;
            RunCase(test, card, stream, start, stop);
        }
        Check(aclrtDestroyEvent(start));
        Check(aclrtDestroyEvent(stop));
        Check(aclrtDestroyStream(stream));
        Check(aclrtResetDevice(card));
        Check(aclFinalize());
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "case " << case_id << ": " << e.what() << '\n';
        return 1;
    }
}
