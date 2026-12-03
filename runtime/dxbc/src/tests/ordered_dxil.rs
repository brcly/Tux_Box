use super::reads_image_before_buffer_store;

const SHADER: &str = r#"define void @main() {
  %1 = call %dx.types.Handle @dx.op.createHandle(i32 57, i8 1, i32 0, i32 0, i1 false)
  %2 = call %dx.types.Handle @dx.op.createHandle(i32 57, i8 0, i32 0, i32 0, i1 false)
  %3 = call %dx.types.ResRet.i32 @dx.op.textureLoad.i32(i32 66, %dx.types.Handle %2, i32 0, i32 0, i32 0, i32 undef, i32 undef, i32 undef, i32 undef)
  %4 = extractvalue %dx.types.ResRet.i32 %3, 0
  call void @dx.op.bufferStore.i32(i32 69, %dx.types.Handle %1, i32 0, i32 undef, i32 %4, i32 undef, i32 undef, i32 undef, i8 1)
  ret void
}
!dx.resources = !{!4}
!dx.entryPoints = !{!10}
!4 = !{!5, !8, null, null}
!5 = !{!6}
!6 = !{i32 0, %"class.Texture2D<vector<unsigned int, 4> >"* undef, !"", i32 0, i32 0, i32 1, i32 2, i32 0, !7}
!8 = !{!9}
!9 = !{i32 0, %struct.RWByteAddressBuffer* undef, !"", i32 0, i32 0, i32 1, i32 11, i1 false, i1 false, i1 false, null}
!10 = !{void ()* @main, !"main", null, !4, !11}
!11 = !{i32 0, i64 16, i32 4, !12}
!12 = !{i32 1, i32 1, i32 1}
"#;

#[test]
fn requires_one_thread_and_all_texture_loads_before_the_first_buffer_store() {
    assert!(reads_image_before_buffer_store(SHADER));
    let float_load = SHADER
        .replace("ResRet.i32", "ResRet.f32")
        .replace("textureLoad.i32", "textureLoad.f32")
        .replace("  call void", "  %5 = bitcast float %4 to i32\n  call void")
        .replace("i32 %4, i32 undef", "i32 %5, i32 undef");
    assert!(reads_image_before_buffer_store(&float_load));
    let load = SHADER.lines().find(|s| s.contains("textureLoad")).unwrap();
    for bad in [
        SHADER.replace("ret void", &format!("{load}\n  ret void")),
        SHADER.replace("ret void", "br label %loop"),
        SHADER.replace("extractvalue", "load"),
        SHADER.replace("bufferStore.i32(i32 69", "atomicBinOp.i32(i32 78"),
        SHADER.replace("i32 11, i1 false", "i32 2, i1 false"),
        SHADER.replace("!12 = !{i32 1,", "!12 = !{i32 2,"),
        SHADER.replace("!11 = !{i32 0, i64 16, i32 4, !12}", "!11 = !{i32 0, i64 16}"),
        SHADER.replace("!dx.resources = !{!4}", "!dx.resources = !{!8}"),
        SHADER.replace("i32 0, i1 false)", "i32 %index, i1 false)"),
        SHADER.replace("void ()* @main", "void ()* @other"),
        format!("{SHADER}\ndefine void @another() {{\n ret void\n}}"),
        SHADER.replace("call void @dx.op.bufferStore", "call void @other.bufferStore"),
    ] {
        assert!(!reads_image_before_buffer_store(&bad), "{bad}");
    }
}
