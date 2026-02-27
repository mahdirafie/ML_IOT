import yaml
import os
import ast
import operator
from typing import List, Dict, Any
from config.settings import settings

class RuleBasedRecommender:
    def __init__(self, rules_path: str = "config/rules.yaml"):
        with open(rules_path, 'r') as f:
            self.rules = yaml.safe_load(f)['rules']

    def evaluate(self, context: Dict) -> List[str]:
        """
        context: dict with keys like 'temperature', 'smoke', etc.
        Returns list of recommendation strings.
        """
        recommendations = []
        for rule in self.rules:
            condition = rule['condition']
            # Very simple evaluation: we'd need a safe eval or a rule parser.
            # For production, use a simple rule engine (e.g., if 'smoke == 1' in condition).
            # Here we'll implement a naive check.
            if self._check_condition(condition, context):
                recommendations.append(rule['recommendation'])
        return recommendations

    def _check_condition(self, condition: str, context: Dict) -> bool:
        # Evaluate a constrained boolean expression without eval.
        try:
            tree = ast.parse(condition, mode="eval")
            return bool(self._eval_expr(tree.body, context))
        except Exception:
            return False

    def _eval_expr(self, node: ast.AST, context: Dict[str, Any]) -> Any:
        bool_ops = {
            ast.And: all,
            ast.Or: any,
        }
        compare_ops = {
            ast.Eq: operator.eq,
            ast.NotEq: operator.ne,
            ast.Lt: operator.lt,
            ast.LtE: operator.le,
            ast.Gt: operator.gt,
            ast.GtE: operator.ge,
        }

        if isinstance(node, ast.BoolOp):
            values = [self._eval_expr(v, context) for v in node.values]
            op = bool_ops.get(type(node.op))
            if op is None:
                raise ValueError("Unsupported boolean operator")
            return op(values)

        if isinstance(node, ast.Compare):
            left = self._eval_expr(node.left, context)
            for op, right_node in zip(node.ops, node.comparators):
                right = self._eval_expr(right_node, context)
                comparator = compare_ops.get(type(op))
                if comparator is None:
                    raise ValueError("Unsupported comparator")
                if not comparator(left, right):
                    return False
                left = right
            return True

        if isinstance(node, ast.Name):
            return context.get(node.id)

        if isinstance(node, ast.Constant):
            return node.value

        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return not bool(self._eval_expr(node.operand, context))

        raise ValueError("Unsupported expression")