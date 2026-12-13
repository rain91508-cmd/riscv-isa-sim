require_either_extension(EXT_INTERNAL_ZFH_MOVE, EXT_ZHINX);
require_fp;
MMU.store<uint16_t>(RS1 + insn.s_imm(), FRS2_H.v);
