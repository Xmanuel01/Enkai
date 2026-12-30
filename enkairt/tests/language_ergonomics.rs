//! Runtime side of the language fixes from the Nommo capability report (gaps 1-5).
use enkaic::compiler::compile_module;
use enkaic::parser::parse_module;
use enkaic::TypeChecker;
use enkairt::object::Obj;
use enkairt::{Value, VM};

/// Type-checks `body` followed by `let __result := <result>`, then runs it with
/// `return <result>` (the checker does not accept a module-level `return`).
fn run(body: &str, result: &str) -> Result<Value, enkairt::error::RuntimeError> {
    let checked = parse_module(&format!(
        "import std::json\n{body}let __result := {result}\n"
    ))
    .expect("parse");
    TypeChecker::new()
        .check_module(&checked)
        .expect("type check");
    let module = parse_module(&format!("{body}return {result}\n")).expect("parse");
    let program = compile_module(&module).expect("compile");
    VM::new(false, false, false, false).run(&program)
}

fn as_string(value: Value) -> String {
    match value {
        Value::Obj(obj) => match obj.as_obj() {
            Obj::String(s) => s.clone(),
            other => panic!("expected String, got {}", other.type_name()),
        },
        other => panic!("expected String, got {other:?}"),
    }
}

#[test]
fn strings_concatenate() {
    let out = run("let a := \"Kenya\"\n", "a + \" county=\" + \"Nairobi\"").expect("run");
    assert_eq!(as_string(out), "Kenya county=Nairobi");
}

#[test]
fn adding_string_and_number_fails_at_runtime_with_kinds() {
    let module = parse_module("let v := json.parse(\"1\")\nreturn \"a\" + v\n").expect("parse");
    let program = compile_module(&module).expect("compile");
    let err = VM::new(false, false, false, false)
        .run(&program)
        .unwrap_err();
    assert!(
        err.to_string().contains("two numbers or two Strings"),
        "{err}"
    );
}

#[test]
fn json_values_support_arithmetic_and_concatenation() {
    let out = run(
        "let c := json.parse(\"{\\\"d_model\\\": 4, \\\"name\\\": \\\"nommo\\\"}\")\n\
         let doubled := c.d_model * 2\n\
         let label := c.name + \"-lm\"\n",
        "label + \":\" + json.stringify(doubled)",
    )
    .expect("run");
    assert_eq!(as_string(out), "nommo-lm:8");
}

#[test]
fn unannotated_function_result_feeds_arithmetic() {
    let out = run(
        "fn twice(x: Int) ::\n    return x * 2\n::fn\n",
        "twice(3) + 1",
    )
    .expect("run");
    assert!(matches!(out, Value::Int(7)), "{out:?}");
}

#[test]
fn length_works_on_lists_json_arrays_strings() {
    let out = run(
        "let xs := [1, 2, 3]\nlet j := json.parse(\"[1, 2, 3, 4]\")\n",
        "xs.length * 100 + j.length * 10 + \"h\u{e9}\".length",
    )
    .expect("run");
    assert!(matches!(out, Value::Int(342)), "{out:?}");
}

#[test]
fn narrowed_optional_runs() {
    let out = run(
        "fn need(s: String) -> String ::\n    return s + \"!\"\n::fn\n\
         fn f(t: String?) -> String ::\n    if t != none ::\n        return need(t)\n    ::if\n    return \"none\"\n::fn\n",
        "f(\"hi\") + f(none)",
    )
    .expect("run");
    assert_eq!(as_string(out), "hi!none");
}

#[test]
fn one_line_else_continuation_runs() {
    let body = "fn grade(t: Int) -> String ::\n    if t == 1 ::\n        return \"one\"\n    ::if else if t == 2 ::\n        return \"two\"\n    ::if else ::\n        return \"many\"\n    ::else\n::fn\n";
    let out = run(body, "grade(1) + grade(2) + grade(9)").expect("run");
    assert_eq!(as_string(out), "onetwomany");
}
