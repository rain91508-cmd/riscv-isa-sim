require_either_extension(EXT_INTERNAL_ZFH_MOVE, EXT_ZHINX);
require_fp;
WRITE_FRD_H(f16(MMU.load<uint16_t>(RS1 + insn.i_imm())));
