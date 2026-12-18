// .mchk zero-copy loader + memory accounting for Machonk.

#include "machonk/engine.h"

#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <mach/mach.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace machonk {

uint64_t getPeakWiredGpuMemoryBytes(id<MTLDevice> device) {
    uint64_t gpu_allocated = 0;
    @autoreleasepool {
        if (device != nil) {
            gpu_allocated = (uint64_t)[device currentAllocatedSize];
        }
    }
    task_vm_info_data_t vm_info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    kern_return_t kr = task_info(mach_task_self(), TASK_VM_INFO,
                                 reinterpret_cast<task_info_t>(&vm_info), &count);
    uint64_t phys_footprint = 0;
    if (kr == KERN_SUCCESS) {
        phys_footprint = (uint64_t)vm_info.phys_footprint;
    }
    // On Apple Silicon unified memory, [device currentAllocatedSize] includes all
    // MTLBuffers (both mmap NoCopy slabs and newBufferWithLength shared buffers),
    // while phys_footprint also counts newBufferWithLength buffers (not read-only
    // file mmap). Taking max avoids double-counting shared Metal buffers!
    return gpu_allocated > phys_footprint ? gpu_allocated : phys_footprint;
}

MchkModel::~MchkModel() { unload(); }

void MchkModel::unload() {
#ifdef __OBJC__
    @autoreleasepool {
        for (auto& s : slabs_) {
            s.buffer = nil;
        }
        device_ = nil;
    }
#endif
    if (map_base_ != nullptr && map_size_ > 0) {
        munmap(map_base_, map_size_);
    }
    if (fd_ >= 0) {
        close(fd_);
    }
    map_base_ = nullptr;
    map_size_ = 0;
    fd_ = -1;
    slabs_.clear();
    tensors_.clear();
    tensor_order_.clear();
    header_ = MchkFileHeader{};
    mapped_bytes_ = 0;
}

const MchkTensorDesc* MchkModel::find(const std::string& name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

const MchkTensorDesc& MchkModel::get(const std::string& name) const {
    const MchkTensorDesc* d = find(name);
    if (!d) {
        fprintf(stderr, "[mchk] FATAL: missing required tensor '%s'\n", name.c_str());
        abort();
    }
    return *d;
}

const uint8_t* MchkModel::tensor_data(const MchkTensorDesc& d) const {
    if (d.slab_id >= slabs_.size() || slabs_[d.slab_id].cpu_base == nullptr) return nullptr;
    return static_cast<const uint8_t*>(slabs_[d.slab_id].cpu_base) + d.data_offset;
}

const uint8_t* MchkModel::tensor_scales(const MchkTensorDesc& d) const {
    if (d.scale_bytes == 0 || d.slab_id >= slabs_.size() ||
        slabs_[d.slab_id].cpu_base == nullptr)
        return nullptr;
    return static_cast<const uint8_t*>(slabs_[d.slab_id].cpu_base) + d.scale_offset;
}

#ifdef __OBJC__
id<MTLBuffer> MchkModel::slab_buffer(uint32_t slab_id) const {
    if (slab_id >= slabs_.size()) return nil;
    return slabs_[slab_id].buffer;
}

static std::string fmt(const char* f, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, f);
    vsnprintf(buf, sizeof(buf), f, ap);
    va_end(ap);
    return std::string(buf);
}

bool MchkModel::load(const std::string& path, id<MTLDevice> device,
                     id<MTLResidencySet> residency_set, std::string* err) {
    auto fail = [&](const std::string& msg) {
        if (err) *err = msg;
        unload();
        return false;
    };
    if (device == nil) return fail("MchkModel::load: nil MTLDevice");
    unload();
    path_ = path;

    fd_ = open(path.c_str(), O_RDONLY);
    if (fd_ < 0) return fail("cannot open model file: " + path);
    struct stat st{};
    if (fstat(fd_, &st) != 0) return fail("fstat failed for " + path);
    const uint64_t file_size = (uint64_t)st.st_size;
    if (file_size < sizeof(MchkFileHeader))
        return fail("model file smaller than MchkFileHeader");
    if (file_size > MCHK_HARD_CAP_BYTES)
        return fail(fmt("HARD 45 GB CAP VIOLATION: file size %llu > %llu bytes",
                        (unsigned long long)file_size,
                        (unsigned long long)MCHK_HARD_CAP_BYTES));

    map_base_ = mmap(nullptr, (size_t)file_size, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (map_base_ == MAP_FAILED) {
        map_base_ = nullptr;
        return fail("mmap failed for " + path);
    }
    map_size_ = (size_t)file_size;

    std::memcpy(&header_, map_base_, sizeof(MchkFileHeader));
    if (header_.magic != MCHK_MAGIC)
        return fail(fmt("bad .mchk magic: 0x%08x", header_.magic));
    if (header_.version != MCHK_VERSION)
        return fail(fmt("unsupported .mchk version: %u", header_.version));
    // HARD ASSERTION on load: total_file_bytes <= 45,000,000,000 (45.0 GB).
    if (header_.total_file_bytes > MCHK_HARD_CAP_BYTES)
        return fail(fmt("HARD 45 GB CAP VIOLATION: total_file_bytes %llu > %llu",
                        (unsigned long long)header_.total_file_bytes,
                        (unsigned long long)MCHK_HARD_CAP_BYTES));
    if (header_.total_file_bytes != file_size)
        return fail(fmt("header total_file_bytes %llu != actual file size %llu",
                        (unsigned long long)header_.total_file_bytes,
                        (unsigned long long)file_size));
    if (header_.num_slabs == 0 || header_.num_slabs > MCHK_MAX_SLABS)
        return fail(fmt("invalid num_slabs: %u", header_.num_slabs));
    if (header_.num_tensors == 0 || header_.num_tensors > 2000000u)
        return fail(fmt("invalid num_tensors: %u", header_.num_tensors));

    // Validate tensor table bounds.
    uint64_t table_bytes = (uint64_t)header_.num_tensors * sizeof(MchkTensorDesc);
    if (header_.tensor_table_offset > file_size ||
        table_bytes > file_size - header_.tensor_table_offset)
        return fail("tensor table out of file bounds");
    if (header_.tensor_table_offset % MCHK_CACHE_ALIGN != 0)
        return fail("tensor_table_offset not 128B aligned");

    // Validate slab descriptors.
    slabs_.resize(header_.num_slabs);
    for (uint32_t i = 0; i < header_.num_slabs; i++) {
        const MchkSlabDesc& sd = header_.slabs[i];
        if (sd.slab_id != i)
            return fail(fmt("slab %u has mismatched slab_id %u", i, sd.slab_id));
        if (sd.file_offset == 0 || sd.file_offset % MCHK_PAGE_ALIGN != 0)
            return fail(fmt("slab %u file_offset %llu not 16 KiB page aligned", i,
                            (unsigned long long)sd.file_offset));
        if (sd.byte_size == 0 || sd.byte_size % MCHK_PAGE_ALIGN != 0)
            return fail(fmt("slab %u byte_size %llu not 16 KiB page aligned", i,
                            (unsigned long long)sd.byte_size));
        if (sd.file_offset > file_size || sd.byte_size > file_size - sd.file_offset)
            return fail(fmt("slab %u out of file bounds", i));
        if (sd.byte_size > (uint64_t)[device maxBufferLength])
            return fail(fmt("slab %u size %llu exceeds device maxBufferLength", i,
                            (unsigned long long)sd.byte_size));
    }

    // Validate every tensor descriptor and build hash map name -> desc.
    const uint8_t* table_ptr =
        static_cast<const uint8_t*>(map_base_) + header_.tensor_table_offset;
    tensor_order_.reserve(header_.num_tensors);
    tensors_.reserve(header_.num_tensors * 2);
    for (uint32_t i = 0; i < header_.num_tensors; i++) {
        MchkTensorDesc d{};
        std::memcpy(&d, table_ptr + (size_t)i * sizeof(MchkTensorDesc), sizeof(MchkTensorDesc));
        size_t name_len = strnlen(d.name, MCHK_NAME_LEN);
        if (name_len == 0 || name_len >= MCHK_NAME_LEN)
            return fail(fmt("tensor %u has invalid name", i));
        if (d.ndim < 1 || d.ndim > 4)
            return fail(fmt("tensor '%s' has invalid ndim %u", d.name, d.ndim));
        if (d.slab_id >= header_.num_slabs)
            return fail(fmt("tensor '%s' slab_id %u out of range", d.name, d.slab_id));
        if (d.data_offset % MCHK_CACHE_ALIGN != 0)
            return fail(fmt("tensor '%s' data_offset %llu not 128B aligned", d.name,
                            (unsigned long long)d.data_offset));
        if (d.data_bytes == 0 ||
            d.data_offset > header_.slabs[d.slab_id].byte_size ||
            d.data_bytes > header_.slabs[d.slab_id].byte_size - d.data_offset)
            return fail(fmt("tensor '%s' data out of slab bounds", d.name));
        if (d.scale_bytes > 0) {
            if (d.scale_offset % MCHK_CACHE_ALIGN != 0)
                return fail(fmt("tensor '%s' scale_offset not 128B aligned", d.name));
            if (d.scale_offset > header_.slabs[d.slab_id].byte_size ||
                d.scale_bytes > header_.slabs[d.slab_id].byte_size - d.scale_offset)
                return fail(fmt("tensor '%s' scales out of slab bounds", d.name));
        }
        if (d.dtype > MCHK_INT8_ROW)
            return fail(fmt("tensor '%s' unknown dtype %u", d.name, d.dtype));
        if (!tensors_.emplace(std::string(d.name, name_len), d).second)
            return fail(fmt("duplicate tensor name '%s'", d.name));
        tensor_order_.push_back(d);
    }

    // Wrap each slab in a zero-copy MTLBuffer and pin it in the residency set.
    slabs_.resize(header_.num_slabs);
    for (uint32_t i = 0; i < header_.num_slabs; i++) {
        const MchkSlabDesc& sd = header_.slabs[i];
        MchkSlabMap& sm = slabs_[i];
        sm.file_offset = sd.file_offset;
        sm.byte_size = sd.byte_size;
        sm.slab_id = sd.slab_id;
        sm.cpu_base = static_cast<uint8_t*>(map_base_) + sd.file_offset;
        id<MTLBuffer> buf =
            [device newBufferWithBytesNoCopy:sm.cpu_base
                                      length:(NSUInteger)sd.byte_size
                                     options:MTLResourceStorageModeShared
                                 deallocator:nil];
        if (buf == nil) {
            return fail(fmt("newBufferWithBytesNoCopy failed for slab %u (%llu bytes)", i,
                            (unsigned long long)sd.byte_size));
        }
        [buf setLabel:[NSString stringWithFormat:@"mchk.slab.%u", i]];
        sm.buffer = buf;
        if (residency_set != nil) {
            [residency_set addAllocation:buf];
        }
    }
    device_ = device;
    mapped_bytes_ = 0;
    for (auto& s : slabs_) mapped_bytes_ += s.byte_size;
    return true;
}

static bool pread_exact(int fd, void* dst, size_t n, uint64_t off) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t got = 0;
    while (got < n) {
        ssize_t r = pread(fd, p + got, n - got, (off_t)(off + got));
        if (r <= 0) return false;
        got += (size_t)r;
    }
    return true;
}

static bool is_routed_expert_blob(const char* name) {
    return std::strstr(name, ".experts_w1_blob") != nullptr ||
           std::strstr(name, ".experts_w2_blob") != nullptr;
}

static inline uint64_t align128(uint64_t v) { return (v + 127ULL) & ~127ULL; }

bool MchkModel::load_dense_only(const std::string& path, id<MTLDevice> device,
                                id<MTLResidencySet> residency_set, std::string* err) {
    auto fail = [&](const std::string& msg) {
        if (err) *err = msg;
        unload();
        return false;
    };
    if (device == nil) return fail("MchkModel::load_dense_only: nil MTLDevice");
    unload();
    path_ = path;

    fd_ = open(path.c_str(), O_RDONLY);
    if (fd_ < 0) return fail("cannot open model file: " + path);
    fcntl(fd_, F_NOCACHE, 1); // Do NOT pollute UBC when reading dense weights!

    struct stat st{};
    if (fstat(fd_, &st) != 0) return fail("fstat failed for " + path);
    const uint64_t file_size = (uint64_t)st.st_size;
    if (file_size < sizeof(MchkFileHeader)) return fail("model file smaller than MchkFileHeader");

    if (!pread_exact(fd_, &header_, sizeof(MchkFileHeader), 0))
        return fail("failed to read MchkFileHeader");
    if (header_.magic != MCHK_MAGIC || header_.version != MCHK_VERSION)
        return fail("invalid .mchk magic or version");

    std::vector<MchkTensorDesc> raw_descs(header_.num_tensors);
    if (!pread_exact(fd_, raw_descs.data(),
                     (size_t)header_.num_tensors * sizeof(MchkTensorDesc),
                     header_.tensor_table_offset)) {
        return fail("failed to read tensor table");
    }

    // Compute total dense byte size (skipping routed expert blobs!)
    uint64_t dense_total = 0;
    for (const auto& d : raw_descs) {
        if (is_routed_expert_blob(d.name)) continue;
        dense_total = align128(dense_total) + align128(d.data_bytes);
        if (d.scale_bytes > 0) dense_total = align128(dense_total) + align128(d.scale_bytes);
    }
    dense_total = ((dense_total + MCHK_PAGE_ALIGN - 1) / MCHK_PAGE_ALIGN) * MCHK_PAGE_ALIGN;

    id<MTLBuffer> dense_buf = [device newBufferWithLength:(NSUInteger)dense_total
                                                  options:MTLResourceStorageModeShared];
    if (dense_buf == nil) {
        return fail(fmt("failed to allocate dense buffer (%llu bytes)",
                        (unsigned long long)dense_total));
    }
    [dense_buf setLabel:@"mchk.dense_slab"];
    if (residency_set != nil) [residency_set addAllocation:dense_buf];

    uint8_t* dst_base = static_cast<uint8_t*>(dense_buf.contents);
    uint64_t cursor = 0;

    tensor_order_.reserve(header_.num_tensors);
    tensors_.reserve(header_.num_tensors * 2);

    for (auto d : raw_descs) {
        size_t name_len = strnlen(d.name, MCHK_NAME_LEN);
        if (is_routed_expert_blob(d.name)) {
            // Keep descriptor metadata (lut, lut_scale, flags, shape) with slab_id = 0, offsets = 0.
            d.slab_id = 0;
            d.data_offset = 0;
            d.scale_offset = 0;
            tensors_.emplace(std::string(d.name, name_len), d);
            tensor_order_.push_back(d);
            continue;
        }
        const uint64_t src_slab_off = header_.slabs[d.slab_id].file_offset;
        uint64_t new_data_off = align128(cursor);
        if (!pread_exact(fd_, dst_base + new_data_off, (size_t)d.data_bytes,
                         src_slab_off + d.data_offset)) {
            return fail(fmt("pread failed for dense tensor '%s'", d.name));
        }
        cursor = new_data_off + d.data_bytes;
        uint64_t new_scale_off = 0;
        if (d.scale_bytes > 0) {
            new_scale_off = align128(cursor);
            if (!pread_exact(fd_, dst_base + new_scale_off, (size_t)d.scale_bytes,
                             src_slab_off + d.scale_offset)) {
                return fail(fmt("pread failed for dense scales '%s'", d.name));
            }
            cursor = new_scale_off + d.scale_bytes;
        }
        d.slab_id = 0;
        d.data_offset = new_data_off;
        d.scale_offset = new_scale_off;
        tensors_.emplace(std::string(d.name, name_len), d);
        tensor_order_.push_back(d);
    }

    close(fd_);
    fd_ = -1;

    slabs_.resize(1);
    slabs_[0].slab_id = 0;
    slabs_[0].file_offset = 0;
    slabs_[0].byte_size = dense_total;
    slabs_[0].cpu_base = dst_base;
    slabs_[0].buffer = dense_buf;
    device_ = device;
    mapped_bytes_ = dense_total;
    return true;
}
#endif

} // namespace machonk
