"""
Multi-Agent Workflow - Custom Tools
Zahid Pasha, 2024
"""
from langchain.tools import Tool
from langchain_community.tools import ShellTool
from typing import List
import subprocess
import tempfile
import os


class CodeTools:
    """Tools for the Developer agent."""

    def get_tools(self) -> List[Tool]:
        return [
            Tool(
                name="code_linter",
                func=self._run_linter,
                description="Run Python linter (flake8/pylint) on code to check style compliance."
            ),
            Tool(
                name="type_checker",
                func=self._run_mypy,
                description="Run mypy type checker on Python code to catch type errors."
            ),
            Tool(
                name="syntax_validator",
                func=self._validate_syntax,
                description="Validate Python syntax by attempting to compile the code."
            ),
            Tool(
                name="dependency_checker",
                func=self._check_imports,
                description="Check if all imports in the code can be resolved."
            )
        ]

    def _run_linter(self, code: str) -> str:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write(code)
            path = f.name
        try:
            result = subprocess.run(
                ["python", "-m", "flake8", "--max-line-length=100", path],
                capture_output=True, text=True, timeout=30
            )
            return result.stdout or "No linting issues found!"
        except Exception as e:
            return f"Linter error: {str(e)}"
        finally:
            os.unlink(path)

    def _run_mypy(self, code: str) -> str:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write(code)
            path = f.name
        try:
            result = subprocess.run(
                ["python", "-m", "mypy", "--ignore-missing-imports", path],
                capture_output=True, text=True, timeout=30
            )
            return result.stdout or "No type errors found!"
        except Exception as e:
            return f"Type checker error: {str(e)}"
        finally:
            os.unlink(path)

    def _validate_syntax(self, code: str) -> str:
        try:
            compile(code, "<string>", "exec")
            return "Syntax is valid."
        except SyntaxError as e:
            return f"Syntax error at line {e.lineno}: {e.msg}"

    def _check_imports(self, code: str) -> str:
        import ast
        try:
            tree = ast.parse(code)
            imports = [node.names[0].name for node in ast.walk(tree) if isinstance(node, ast.Import)]
            import_froms = [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module]
            all_imports = imports + import_froms
            return f"Found imports: {all_imports}. Manual verification needed for availability."
        except Exception as e:
            return f"Import analysis failed: {str(e)}"


class GitHubTools:
    """Tools for GitHub operations (simulated/placeholder)."""

    def get_tools(self) -> List[Tool]:
        return [
            Tool(
                name="create_branch",
                func=self._create_branch,
                description="Create a new Git branch for the feature. Args: branch_name, base_branch"
            ),
            Tool(
                name="commit_code",
                func=self._commit_code,
                description="Simulate committing code with a message. Args: files, message"
            ),
            Tool(
                name="create_pr",
                func=self._create_pr,
                description="Simulate creating a Pull Request. Args: branch, title, description"
            )
        ]

    def _create_branch(self, args: str) -> str:
        return f"Branch created: {args}"

    def _commit_code(self, args: str) -> str:
        return f"Code committed: {args}"

    def _create_pr(self, args: str) -> str:
        return f"PR created: {args}"


class TestTools:
    """Tools for the QA agent."""

    def get_tools(self) -> List[Tool]:
        return [
            Tool(
                name="security_scanner",
                func=self._security_scan,
                description="Run basic security checks on Python code (eval, exec, hardcoded secrets)."
            ),
            Tool(
                name="complexity_analyzer",
                func=self._analyze_complexity,
                description="Analyze cyclomatic complexity of Python code."
            ),
            Tool(
                name="test_generator",
                func=self._generate_tests,
                description="Generate unit test stubs for Python functions."
            )
        ]

    def _security_scan(self, code: str) -> str:
        issues = []
        dangerous = ["eval(", "exec(", "__import__(", "subprocess.call", "os.system"]
        for pattern in dangerous:
            if pattern in code:
                issues.append(f"Potential security risk: {pattern} found")
        if "password" in code.lower() or "secret" in code.lower() or "token" in code.lower():
            issues.append("Possible hardcoded credentials detected - manual review required")
        return "\n".join(issues) if issues else "No obvious security issues found."

    def _analyze_complexity(self, code: str) -> str:
        import ast
        try:
            tree = ast.parse(code)
            complexities = []
            for node in ast.walk(tree):
                if isinstance(node, (ast.If, ast.For, ast.While, ast.ExceptHandler)):
                    complexities.append(type(node).__name__)
            return f"Found {len(complexities)} branching points. Complexity assessment: {'High' if len(complexities) > 10 else 'Moderate' if len(complexities) > 5 else 'Low'}."
        except Exception as e:
            return f"Complexity analysis failed: {str(e)}"

    def _generate_tests(self, code: str) -> str:
        import ast
        try:
            tree = ast.parse(code)
            functions = [node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and not node.name.startswith("_")]
            tests = []
            for func in functions:
                tests.append(f"def test_{func}():\n    # TODO: Implement test for {func}\n    pass\n")
            return "Generated test stubs:\n" + "\n".join(tests)
        except Exception as e:
            return f"Test generation failed: {str(e)}"

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10
