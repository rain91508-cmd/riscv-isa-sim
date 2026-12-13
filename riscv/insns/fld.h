require_either_extension('D', EXT_ZDINX);
require_fp;
WRITE_FRD_D(f64(MMU.load<uint64_t>(RS1 + insn.i_imm())));
