import sys
def edit(p, pairs):
    s=open(p).read()
    for old,new in pairs:
        assert s.count(old)==1, (p, old, s.count(old))
        s=s.replace(old,new)
    open(p,'w').write(s)
v=sys.argv[1]
D='src/backends/nerve/'
if 'acquire' in v:
    edit(D+'device.cpp', [('''     &qmd::version3, ampere_parameters, true, false},''','''     &qmd::version3, ampere_parameters, true, true},''')])
if 'vidmem' in v:
    edit(D+'device_internal.hpp', [('''  Memory signal, staging, stack;''','''  Memory signal, staging, stack;
  Control stages_word;''')])
    edit(D+'device.cpp', [
     ('''  signal = allocate_pinned(page);''','''  signal = allocate_pinned(page);
  stages_word = take_control(64, 64);
  std::memset(stages_word.host, 0, 64);'''),
     ('''      const std::uint32_t done = signals[finished_stages_slot];''','''      const std::uint32_t done = *reinterpret_cast<const volatile std::uint32_t *>(stages_word.host);'''),
     ('''std::uint64_t Gpu::finished_stages_signal() const { return signal.address + finished_stages_slot * 4; }''','''std::uint64_t Gpu::finished_stages_signal() const { return stages_word.address; }'''),
    ])
if 'nowfi' in v:
    edit(D+'device.cpp', [('''        {low(sequence_word), high(sequence_word), sequence, 0, NVC56F_SEM_EXECUTE_RELEASE_WFI});
  const std::uint64_t at''','''        {low(sequence_word), high(sequence_word), sequence, 0,
         generation->finishes_faulted_launches && !work->stages.empty() ? NVC56F_SEM_EXECUTE_RELEASE : NVC56F_SEM_EXECUTE_RELEASE_WFI});
  const std::uint64_t at''')])
