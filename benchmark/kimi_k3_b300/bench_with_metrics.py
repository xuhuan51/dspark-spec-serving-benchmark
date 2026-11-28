"""Extend the pinned SGLang benchmark output with exact final request fields."""
from importlib.util import find_spec
from pathlib import Path

SPEC_FIELDS = (
    "spec_accept_length",
    "spec_accept_rate",
    "spec_num_correct_drafts",
    "spec_num_proposed_drafts",
    "spec_verify_ct",
)


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise RuntimeError("SGLang benchmark source differs from the validated revision")
    return source.replace(before, after, 1)


def main():
    module = find_spec("sglang.benchmark.serving")
    if module is None or module.origin is None:
        raise RuntimeError("The container does not provide sglang.benchmark.serving")
    path = Path(module.origin)
    source = path.read_text(encoding="utf-8")
    marker = '                                    "spec_accept_length"\n                                ]\n'
    source = replace_once(source, marker, marker + (
        "                                output.final_spec_metrics = {\n"
        "                                    key: _meta_info[key] for key in SPEC_FIELDS\n"
        "                                    if key in _meta_info\n"
        "                                }\n"
    ))
    marker = '        "errors": [output.error for output in outputs],\n'
    source = replace_once(source, marker, marker + (
        '        "request_e2e_s": [output.latency if output.success else None for output in outputs],\n'
        '        "request_spec": [getattr(output, "final_spec_metrics", None) for output in outputs],\n'
    ))
    marker = "    if args.cache_report:\n        result_details"
    source = replace_once(source, marker, (
        '    spec_rows = [row for row in result_details["request_spec"] if row]\n'
        '    proposed = sum(row.get("spec_num_proposed_drafts", 0) for row in spec_rows)\n'
        '    if proposed:\n'
        '        accepted = sum(row.get("spec_num_correct_drafts", 0) for row in spec_rows)\n'
        '        result["spec_accepted_drafts"] = accepted\n'
        '        result["spec_proposed_drafts"] = proposed\n'
        '        result["spec_accept_rate_pooled"] = accepted / proposed\n'
        '        result["spec_request_coverage"] = len(spec_rows)\n\n'
    ) + marker)
    globals().update(__file__=str(path), __package__=module.parent)
    # Execute upstream's CLI from this process. Model serving lives in a separate process.
    exec(compile(source, str(path), "exec"), globals())


if __name__ == "__main__":
    main()
