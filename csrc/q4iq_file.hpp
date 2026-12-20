#pragma once

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <unordered_map>
#include "model_format_iq.hpp"

namespace q4iq {

// Flat .q4iq reader shared by CUDA IQ and Metal. Read one table entry at a time
// so an untrusted tensor count never becomes an allocation size.
struct Q4IQFile {
    std::string path;
    FILE* fp = nullptr;
    Q4IQHeader hdr{};
    std::unordered_map<std::string, Q4IQTensorEntry> map;

    Q4IQFile() = default;
    Q4IQFile(const Q4IQFile&) = delete;
    Q4IQFile& operator=(const Q4IQFile&) = delete;
    ~Q4IQFile() { close(); }

    void close() {
        if (fp) std::fclose(fp);
        fp = nullptr;
        map.clear();
        hdr = {};
    }

    bool try_open(const std::string& p) {
        close();
        path = p;
        fp = std::fopen(p.c_str(), "rb");
        if (!fp) { std::fprintf(stderr, "Cannot open %s\n", p.c_str()); return false; }
        if (std::fread(&hdr, sizeof(hdr), 1, fp) != 1 || hdr.magic != Q4IQ_MAGIC || hdr.version != Q4IQ_VERSION) {
            std::fprintf(stderr, "Invalid .q4iq header in %s\n", p.c_str());
            close();
            return false;
        }
        const int64_t length = seek(0, SEEK_END) ? -1 : tell();
        if (length < 0 || uint64_t(length) != hdr.total_size || hdr.data_offset > hdr.total_size ||
            !hdr.n_tensors || sizeof(hdr) + uint64_t(hdr.n_tensors) * sizeof(Q4IQTensorEntry) > hdr.data_offset ||
            seek(sizeof(hdr), SEEK_SET)) {
            std::fprintf(stderr, "Invalid .q4iq table size in %s\n", p.c_str());
            close();
            return false;
        }
        for (uint32_t i = 0; i < hdr.n_tensors; ++i) {
            Q4IQTensorEntry e;
            if (std::fread(&e, sizeof(e), 1, fp) != 1 || !e.name[0] || !std::memchr(e.name, 0, sizeof(e.name)) ||
                e.offset < hdr.data_offset || e.offset > hdr.total_size || e.nbytes > hdr.total_size - e.offset ||
                !valid_size(e) || !map.emplace(e.name, e).second) {
                std::fprintf(stderr, "Invalid .q4iq tensor %u in %s\n", i, p.c_str());
                close();
                return false;
            }
        }
        return true;
    }

    void open(const std::string& p) {
        if (!try_open(p)) std::exit(1);
    }

    const Q4IQTensorEntry& entry(const std::string& name) const {
        auto it = map.find(name);
        if (it == map.end()) {
            std::fprintf(stderr, "Missing tensor '%s' in %s\n", name.c_str(), path.c_str());
            std::exit(1);
        }
        return it->second;
    }

    bool has(const std::string& name) const { return map.find(name) != map.end(); }

    void read_slice(uint64_t file_off, void* dst, size_t nbytes) {
        if (!fp || file_off > hdr.total_size || nbytes > hdr.total_size - file_off ||
            seek((int64_t)file_off, SEEK_SET)) {
            std::fprintf(stderr, "Invalid .q4iq read in %s\n", path.c_str()); std::exit(1);
        }
        size_t done = 0;
        uint8_t* p = reinterpret_cast<uint8_t*>(dst);
        while (done < nbytes) {
            size_t chunk = std::min<size_t>(nbytes - done, 64ULL << 20);
            size_t got = std::fread(p + done, 1, chunk, fp);
            if (got == 0) { std::fprintf(stderr, "Short read in %s\n", path.c_str()); std::exit(1); }
            done += got;
        }
    }

    void read_tensor_host(const std::string& name, void* dst) {
        const auto& e = entry(name);
        read_slice(e.offset, dst, e.nbytes);
    }

private:
    int seek(int64_t offset, int origin) const {
#ifdef _WIN32
        return _fseeki64(fp, offset, origin);
#else
        return fseeko(fp, offset, origin);
#endif
    }

    int64_t tell() const {
#ifdef _WIN32
        return _ftelli64(fp);
#else
        return ftello(fp);
#endif
    }

    static bool valid_size(const Q4IQTensorEntry& e) {
        if (!e.ndim || e.ndim > 4 || !e.nbytes) return false;
        const std::string_view name(e.name);
        // These tensors are copied into fixed-size host buffers by both engines.
        if ((name == "cvec.dirs" && e.nbytes != NUM_LAYERS * HIDDEN_SIZE * sizeof(float)) ||
            (name == "cvec.scales" && e.nbytes != NUM_LAYERS * sizeof(float)) ||
            (name.size() >= 9 && name.substr(name.size() - 9) == ".moe.meta" && e.nbytes != 7 * sizeof(int64_t)))
            return false;
        uint64_t block = ggml_blck_size(e.ggml_type), bytes = ggml_type_size(e.ggml_type);
        if (!block || !bytes) return false;
        // The packer stores .moe.blobs dimensions in padded bytes, even for quantized experts.
        if (name.size() >= 10 && name.substr(name.size() - 10) == ".moe.blobs") block = bytes = 1;
        for (uint32_t i = 0; i < e.ndim; ++i) {
            if (e.shape[i] <= 0) return false;
            uint64_t dim = (uint64_t)e.shape[i];
            if (i + 1 == e.ndim) {
                if (dim % block) return false;
                dim /= block;
            }
            if (dim > e.nbytes / bytes) return false;
            bytes *= dim;
        }
        return bytes == e.nbytes;
    }
};

} // namespace q4iq
