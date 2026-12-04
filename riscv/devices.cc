#include "devices.h"
#include "mmu.h"
#include <stdexcept>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

mmio_device_map_t& mmio_device_map()
{
  static mmio_device_map_t device_map;
  return device_map;
}

static auto empty_device = rom_device_t(std::vector<char>());

bus_t::bus_t()
  : bus_t(&empty_device)
{
}

bus_t::bus_t(abstract_device_t* fallback)
  : fallback(fallback)
{
}

void bus_t::add_device(reg_t addr, abstract_device_t* dev)
{
  // Allow empty devices by omitting them
  auto size = dev->size();
  if (size == 0)
    return;

  // Reject devices that overflow address size
  if (addr + size - 1 < addr) {
    fprintf(stderr, "device at [%" PRIx64 ", %" PRIx64 ") overflows address size\n",
            addr, addr + size);
    abort();
  }

  // Reject devices that overlap other devices
  if (auto it = devices.upper_bound(addr);
      (it != devices.end() && addr + size - 1 >= it->first) ||
      (it != devices.begin() && (it--, it->first + it->second->size() - 1 >= addr))) {
    fprintf(stderr, "devices at [%" PRIx64 ", %" PRIx64 ") and [%" PRIx64 ", %" PRIx64 ") overlap\n",
            it->first, it->first + it->second->size(), addr, addr + size);
    abort();
  }

  devices[addr] = dev;
}

bool bus_t::load(reg_t addr, size_t len, uint8_t* bytes)
{
  if (auto [base, dev] = find_device(addr, len); dev)
    return dev->load(addr - base, len, bytes);
  return false;
}

bool bus_t::store(reg_t addr, size_t len, const uint8_t* bytes)
{
  if (auto [base, dev] = find_device(addr, len); dev)
    return dev->store(addr - base, len, bytes);
  return false;
}

reg_t bus_t::size()
{
  if (auto last = devices.rbegin(); last != devices.rend())
    return last->first + last->second->size();
  return 0;
}

std::pair<reg_t, abstract_device_t*> bus_t::find_device(reg_t addr, size_t len)
{
  if (unlikely(!len || addr + len - 1 < addr))
    return std::make_pair(0, nullptr);

  // Obtain iterator to device immediately after the one that might match
  auto it_after = devices.upper_bound(addr);
  reg_t base, size;
  if (likely(it_after != devices.begin())) {
    // Obtain iterator to device that might match
    auto it = std::prev(it_after);
    base = it->first;
    size = it->second->size();
    if (likely(addr - base + len - 1 < size)) {
      // it fully contains [addr, addr + len)
      return std::make_pair(it->first, it->second);
    }
  }

  if (unlikely((it_after != devices.end() && addr + len - 1 >= it_after->first)
      || (it_after != devices.begin() && addr - base < size))) {
    // it_after or it contains part of, but not all of, [addr, add + len)
    return std::make_pair(0, nullptr);
  }

  // No matching device
  return std::make_pair(0, fallback);
}

const std::map<reg_t, abstract_device_t*>& bus_t::get_devices() const {
    return devices;
}

mem_t::mem_t(reg_t size)
  : sz(size)
{
  if (size == 0 || size % PGSIZE != 0)
    throw std::runtime_error("memory size must be a positive multiple of 4 KiB");
}

mem_t::~mem_t()
{
  for (auto& entry : sparse_memory_map)
    free(entry.second);
}

bool mem_t::load_store(reg_t addr, size_t len, uint8_t* bytes, bool store)
{
  if (addr + len < addr || addr + len > sz)
    return false;

  while (len > 0) {
    auto n = std::min(PGSIZE - (addr % PGSIZE), reg_t(len));

    if (store)
      memcpy(this->contents(addr), bytes, n);
    else
      memcpy(bytes, this->contents(addr), n);

    addr += n;
    bytes += n;
    len -= n;
  }

  return true;
}

char* mem_t::contents(reg_t addr) {
  reg_t ppn = addr >> PGSHIFT, pgoff = addr % PGSIZE;
  auto search = sparse_memory_map.find(ppn);
  if (search == sparse_memory_map.end()) {
    auto res = (char*)calloc(PGSIZE, 1);
    if (res == nullptr)
      throw std::bad_alloc();
    sparse_memory_map[ppn] = res;
    return res + pgoff;
  }
  return search->second + pgoff;
}

void mem_t::dump(std::ostream& o) {
  const char empty[PGSIZE] = {0};
  for (reg_t i = 0; i < sz; i += PGSIZE) {
    reg_t ppn = i >> PGSHIFT;
    auto search = sparse_memory_map.find(ppn);
    if (search == sparse_memory_map.end()) {
      o.write(empty, PGSIZE);
    } else {
      o.write(sparse_memory_map[ppn], PGSIZE);
    }
  }
}

shared_mem_t::shared_mem_t(const char* path)
{
  fd = open(path, O_RDWR);
  if (fd < 0)
    throw std::runtime_error(std::string("shared_mem_t: cannot open ") + path);
  struct stat st;
  if (fstat(fd, &st) != 0 || st.st_size == 0 || st.st_size % PGSIZE != 0)
    throw std::runtime_error(std::string("shared_mem_t: bad size for ") + path);
  sz = st.st_size;
  void* p = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  if (p == MAP_FAILED)
    throw std::runtime_error(std::string("shared_mem_t: mmap failed for ") + path);
  base = (char*)p;
}

shared_mem_t::~shared_mem_t()
{
  munmap(base, sz);
  close(fd);
}

char* shared_mem_t::contents(reg_t addr)
{
  // LGPU watch hook: a page carrying an enabled GPU-space
  // watch entry declines the MMU's direct-host-pointer fast
  // path — returning nullptr marks the page MMIO (see
  // sim_t::addr_to_mem), so every firmware access to it
  // traverses load()/store() here and the hook in store()
  // sees the writes. All other pages keep the fast path.
  // The watched set is fixed by the firmware's boot
  // assignment (spec §2.3) and the ring pages are first
  // touched only after it is programmed, so a page's cached
  // TLB disposition cannot go stale in this design.
  if (watch_reg) {
    volatile uint32_t* reg32 = (volatile uint32_t*)watch_reg;
    if (reg32[LGPU_REG_WATCH_COMMIT / 4] != 0) {
      const lgpu_watch_entry* tab =
          (const lgpu_watch_entry*)(base + LGPU_WATCHTAB_OFF);
      for (uint32_t i = 0; i < LGPU_WATCH_TABLE_SIZE; i++) {
        const lgpu_watch_entry& e = tab[i];
        if (e.enable && e.space == LGPU_WATCH_SPACE_GPU &&
            e.base / PGSIZE == addr / PGSIZE)
          return nullptr;
      }
    }
  }
  return base + addr;
}

bool shared_mem_t::load(reg_t addr, size_t len, uint8_t* bytes)
{
  if (addr + len < addr || addr + len > sz)
    return false;
  memcpy(bytes, base + addr, len);
  return true;
}

// The LGPU watch evaluation, shared by the two hooked store
// paths (see devices.h). gpu_base is the GPU window (the
// watch table lives in it), reg_base the register page (the
// commit register gates the hook; the notify state lives in
// it). The writer is the firmware (LGPU_BLK_EXEC), so an
// entry it owned would be self-masked — it owns none (§2.7).
// Evaluation is address-only, any overlap trips, per store —
// the same trigger semantics as the block-side bus snoop.
static void lgpu_watch_evaluate(const char* gpu_base,
                                volatile char* reg_base,
                                uint32_t space, uint64_t off,
                                uint64_t len)
{
  if (!gpu_base || !reg_base || !len)
    return;
  volatile uint32_t* reg32 = (volatile uint32_t*)reg_base;
  if (reg32[LGPU_REG_WATCH_COMMIT / 4] == 0)
    return;  // no active table generation
  const lgpu_watch_entry* tab =
      (const lgpu_watch_entry*)(gpu_base + LGPU_WATCHTAB_OFF);
  for (uint32_t i = 0; i < LGPU_WATCH_TABLE_SIZE; i++) {
    const lgpu_watch_entry& e = tab[i];
    if (!e.enable || !e.size)
      continue;
    if (e.space != space)
      continue;
    if (e.owner == LGPU_BLK_EXEC_ID)
      continue;  // writer self-mask
    if (e.owner >= LGPU_BLK_COUNT_ID || e.slot >= 32)
      continue;
    if (off >= e.base + e.size || e.base >= off + len)
      continue;
    volatile uint32_t* pend =
        &reg32[(LGPU_REG_WATCH_STAT + 8 * e.owner) / 4];
    volatile uint32_t* wake =
        &reg32[(LGPU_REG_WATCH_STAT + 8 * e.owner + 4) / 4];
    *pend = *pend | (1u << e.slot);
    *wake = *wake + 1;
  }
}

bool shared_mem_t::store(reg_t addr, size_t len, const uint8_t* bytes)
{
  if (addr + len < addr || addr + len > sz)
    return false;
  memcpy(base + addr, bytes, len);
  // LGPU watch hook: a firmware store into the GPU window is
  // a firmware communication write — report it (§2.1).
  lgpu_watch_evaluate(base, watch_reg, LGPU_WATCH_SPACE_GPU,
                      addr, len);
  return true;
}

void shared_mem_t::dump(std::ostream& o)
{
  o.write(base, sz);
}

shared_page_device_t::shared_page_device_t(const char* path, reg_t size)
  : sz(size)
{
  fd = open(path, O_RDWR);
  if (fd < 0)
    throw std::runtime_error(std::string("shared_page_device_t: cannot open ") + path);
  void* p = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  if (p == MAP_FAILED)
    throw std::runtime_error(std::string("shared_page_device_t: mmap failed for ") + path);
  base = (volatile char*)p;
}

shared_page_device_t::~shared_page_device_t()
{
  munmap((void*)base, sz);
  close(fd);
}

bool shared_page_device_t::load(reg_t addr, size_t len, uint8_t* bytes)
{
  if (addr + len < addr || addr + len > sz)
    return false;
  for (size_t i = 0; i < len; i++)
    bytes[i] = base[addr + i];
  return true;
}

bool shared_page_device_t::store(reg_t addr, size_t len, const uint8_t* bytes)
{
  if (addr + len < addr || addr + len > sz)
    return false;
  for (size_t i = 0; i < len; i++)
    base[addr + i] = bytes[i];
  // LGPU watch hook: a firmware write to the register page
  // (its doorbell writes) is reported like a data write
  // (§2.1/§2.4).
  lgpu_watch_evaluate(watch_gpu, base, LGPU_WATCH_SPACE_REG,
                      addr, len);
  return true;
}

external_sim_device_t::external_sim_device_t(abstract_sim_if_t* sim) 
  : external_simulator(sim) {}

void external_sim_device_t::set_simulator(abstract_sim_if_t* sim) {
  external_simulator = sim;
}

bool external_sim_device_t::load(reg_t addr, size_t len, uint8_t* bytes) {
  if (unlikely(external_simulator == nullptr)) return false;
  return external_simulator->load(addr, len, bytes);
}

bool external_sim_device_t::store(reg_t addr, size_t len, const uint8_t* bytes) {
  if (unlikely(external_simulator == nullptr)) return false;
  return external_simulator->store(addr, len, bytes);
}

reg_t external_sim_device_t::size() {
  if (unlikely(external_simulator == nullptr)) return 0;
  return PGSIZE; // TODO: proper size
}
