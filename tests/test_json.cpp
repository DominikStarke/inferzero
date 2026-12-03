// CPU-only checks of src/json.h on input a client can send: numbers must be whole tokens, \u escapes four hex
// digits, a repeated key keeps its last value (in linear time), non-finite numbers serialize as null and as_int
// never converts an out-of-range double. And tools/json_constraint.h's whitespace and maxItems bounds (#132).
#include "../src/json.h"
#include "../tools/json_constraint.h"
#include <chrono>
#include <cstdio>
#include <string>

static int fails = 0;
static void check(const char* name, bool ok) {
  printf("%s %s\n", ok ? "ok  " : "FAIL", name);
  fails += !ok;
}
static bool parses(const std::string& s) {
  Json j;
  return Json::try_parse(s, j);
}

int main() {
  check("number", parses("1.5") && parses("-2e3") && parses("[0, 1, 2]"));
  check("1.0.0 refused", !parses("1.0.0"));
  check("1e refused", !parses("1e"));
  check("-- refused", !parses("--1"));
  check("1e999 refused (not finite)", !parses("1e999"));
  check("\\u0041 = A", [] { Json j; return Json::try_parse("\"\\u0041\"", j) && j.as_string() == "A"; }());
  check("\\u12 refused", !parses("\"\\u12\""));
  check("\\uZZZZ refused", !parses("\"\\uZZZZ\""));
  {
    Json j;
    const bool ok = Json::try_parse(R"({"a": 1, "b": 2, "a": 3})", j);
    check("repeated key: last wins, one entry", ok && j["a"].as_int() == 3 && j.size() == 2 && j.dump() == R"({"a":3,"b":2})");
  }
  {
    std::string big = "{";
    for (int i = 0; i < 200000; ++i) big += (i ? ",\"k" : "\"k") + std::to_string(i % 1000) + "\":" + std::to_string(i);
    big += "}";
    const auto t0 = std::chrono::steady_clock::now();
    Json j;
    const bool ok = Json::try_parse(big, j);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    check("200,000 keys (1,000 distinct) in under 2 s", ok && j.size() == 1000 && j["k5"].as_int() == 199005 && ms < 2000);
  }
  {
    Json o = Json::object();
    o.set("x", Json(std::nan("")));
    o.set("y", Json(1e300));
    check("nan serializes as null", o.dump().find("\"x\":null") != std::string::npos);
    check("as_int of 1e300 is the default", o["y"].as_int(-7) == -7);
  }
  {
    // (#132: pretty-printed JSON with 2-space indents at depths 4 and 5, objects free-form at the bottom, strict
    //  json_schema and json_object; every prefix of the text must stay open, the whole text DONE)
    Json sc;
    Json::try_parse(R"({"type":"object","required":["a"],"properties":{"a":{"type":"object","properties":{"b":{
      "type":"object","properties":{"c":{"type":"object","properties":{"d":{"type":"object",
      "additionalProperties":true},"e":{"type":"array","items":{"type":"object"}}}}}}}}}})", sc);
    const std::string text =
        "{\n  \"a\": {\n    \"b\": {\n      \"c\": {\n        \"d\": {\n          \"k1\": \"v\",\n          \"k2\": 1\n"
        "        },\n        \"e\": [\n          {\n            \"x\": true\n          }\n        ]\n      }\n    }\n  }\n}";
    for (int mode = 0; mode < 2; ++mode) {
      jcon::Checker c(mode ? Json::object() : sc, mode == 1);
      bool open = true;
      for (size_t n = 1; n < text.size() && open; ++n) open = c.check(text.substr(0, n)) == jcon::PARTIAL;
      check(mode ? "#132 json_object, depth 5 indents: every prefix open" : "#132 schema, depth 5 indents: every prefix open", open);
      check(mode ? "#132 json_object, depth 5 indents: done" : "#132 schema, depth 5 indents: done", c.check(text) == jcon::DONE);
    }
    jcon::Checker any(Json::object(), false);
    check("whitespace: 32 spaces on a line open", any.check("{" + std::string(32, ' ')) == jcon::PARTIAL);
    check("whitespace: 33 spaces refused", any.check("{" + std::string(33, ' ')) == jcon::FAIL);
    check("whitespace: 2 line breaks open, \\r\\n one", any.check("{\r\n\n" + std::string(20, ' ')) == jcon::PARTIAL);
    check("whitespace: 3 line breaks refused", any.check("{\n\n\n") == jcon::FAIL);
    check("whitespace: padding bounded (2 lines of 32 spaces, then more refused)",
          any.check("{" + std::string(32, ' ') + "\n" + std::string(32, '\t') + "\n" + std::string(33, ' ')) == jcon::FAIL);
  }
  {
    // (#132: maxItems reached, only ']' may follow: the comma used to be taken and the answer ended "...},")
    Json sc;
    Json::try_parse(R"({"type":"array","maxItems":2,"items":{"type":"object"}})", sc);
    jcon::Checker c(sc, false);
    check("maxItems 2: a third comma refused", c.check("[{}, {},") == jcon::FAIL);
    check("maxItems 2: ']' after two", c.check("[{}, {}]") == jcon::DONE);
    check("maxItems 2: open after two", c.check("[{}, {} ") == jcon::PARTIAL);
    check("maxItems 2: a second comma taken", c.check("[{}, ") == jcon::PARTIAL);
    Json z;
    Json::try_parse(R"({"type":"array","maxItems":0})", z);
    jcon::Checker c0(z, false);
    check("maxItems 0: only []", c0.check("[]") == jcon::DONE && c0.check("[1") == jcon::FAIL);
  }
  printf(fails ? "test_json: %d failed\n" : "test_json: all passed\n", fails);
  return fails ? 1 : 0;
}
