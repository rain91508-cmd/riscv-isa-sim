require_either_extension('F', EXT_ZFINX);
require_fp;
MMU.store<uint32_t>(RS1 + insn.s_imm(), FRS2_F.v);
