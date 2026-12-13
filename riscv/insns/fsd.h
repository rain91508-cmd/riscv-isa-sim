require_either_extension('D', EXT_ZDINX);
require_fp;
MMU.store<uint64_t>(RS1 + insn.s_imm(), FRS2_D.v);
