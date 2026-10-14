"""Test the text node without importing ComfyUI's plugin registration."""

import importlib.util
import unittest
from pathlib import Path
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[1] / "text.py"
spec = importlib.util.spec_from_file_location("text_node", SOURCE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class TextTemplateTests(unittest.TestCase):
    def setUp(self):
        self.node = module.TextTemplate()

    def assertMessage(self, template, expected, **inputs):
        with self.assertRaises(ValueError) as caught:
            self.node.render(template, **inputs)
        self.assertEqual(str(caught.exception), expected)

    def test_literal_error_stops_rendering(self):
        self.assertMessage('{{ error("Stop here") }}{{ missing.value }}', "Stop here")

    def test_templated_message(self):
        self.assertMessage(
            '{{ error("Invalid {{ input_1 | upper }}: {{ input_2 }}") }}',
            "Invalid COUNT: -3",
            input_1="count",
            input_2=-3,
        )

    def test_formatted_expression(self):
        self.assertMessage(
            '{{ error("Invalid value: " ~ input_1) }}', "Invalid value: 42", input_1=42
        )

    def test_local_variable(self):
        self.assertMessage(
            '{% set reason = "missing" %}{{ error("Input is {{ reason }}") }}',
            "Input is missing",
        )

    def test_loop_expression(self):
        self.assertMessage(
            '{% for item in input_1 %}{{ error("Invalid: " ~ item) }}{% endfor %}',
            "Invalid: bad",
            input_1=["bad"],
        )

    def test_conditional_error(self):
        template = '{% if not input_1 %}{{ error("Missing input") }}{% endif %}OK'
        self.assertMessage(template, "Missing input", input_1="")
        self.assertEqual(self.node.render(template, input_1="valid"), ("OK",))

    def test_recursive_rendering(self):
        self.assertMessage(
            "{{ input_1 }}", "Nested failure", input_1='{{ error("Nested failure") }}'
        )

    def test_existing_rendering(self):
        self.assertEqual(
            self.node.render("{{ input_1 }} {{ bool(input_2) }}", input_1=" hi ", input_2=1),
            ("hi True",),
        )

    def test_random_integer_bounds(self):
        for helper in ("randint", "random.randint"):
            for bound in (-5, 0, 100):
                with self.subTest(helper=helper, bound=bound):
                    self.assertEqual(
                        self.node.render(f"{{{{ {helper}({bound}, {bound}) }}}}"),
                        (str(bound),),
                    )
            for _ in range(20):
                value = int(self.node.render(f"{{{{ {helper}(1, 100) }}}}")[0])
                self.assertTrue(1 <= value <= 100)
            with self.assertRaises(ValueError):
                self.node.render(f"{{{{ {helper}(2, 1) }}}}")

    def test_random_module_and_builtin_filter(self):
        self.assertEqual(
            self.node.render("{{ random.choice(['red']) }} {{ range(7, 8) | random }}"),
            ("red 7",),
        )

    def test_random_in_recursive_template_and_error(self):
        self.assertEqual(
            self.node.render("{{ input_1 }}", input_1="{{ randint(9, 9) }}"),
            ("9",),
        )
        self.assertMessage('{{ error("Value: {{ randint(9, 9) }}") }}', "Value: 9")

    def test_each_random_call_is_evaluated(self):
        with patch.object(module.random, "randint", side_effect=[1, 100]) as draw:
            self.assertEqual(
                self.node.render("{{ randint(1, 100) }} {{ random.randint(1, 100) }}"),
                ("1 100",),
            )
            self.assertEqual(draw.call_args_list, [((1, 100),), ((1, 100),)])


if __name__ == "__main__":
    unittest.main()
