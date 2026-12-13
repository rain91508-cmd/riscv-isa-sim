require_either_extension('F', EXT_ZFINX);
require_fp;
WRITE_FRD_F(f32(MMU.load<uint32_t>(RS1 + insn.i_imm())));
