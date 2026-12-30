#!/usr/bin/env python3
"""
Real Lean Proof Verification Script

This script performs actual Lean compilation and verification,
providing accurate results that reflect the true state of mathematical proofs.
"""

import subprocess
import json
import os
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SORRY_WARNING = re.compile(r"declaration uses [`'\"]?sorry")
_SORRY_LINE = re.compile(r":(\d+):\d+:\s*warning: declaration uses [`'\"]?sorry")


def _lean_command(abs_path: str) -> tuple[list[str], str]:
    """Return the Lean command and working directory for project-aware checks."""
    lake = shutil.which("lake")
    if lake:
        return [lake, "env", "lean", abs_path], str(_REPO_ROOT)
    return ["lean", abs_path], os.path.dirname(abs_path)


def run_lean_verification(lean_file_path: str) -> dict:
    """
    Run actual Lean verification on a file and return HONEST results only.

    This function NEVER generates fake results. It only reports what actually happens
    during Lean compilation and verification.

    Args:
        lean_file_path: Path to the Lean file to verify

    Returns:
        Dictionary containing only real verification results
    """
    # Convert to absolute path
    abs_path = os.path.abspath(lean_file_path)

    if not os.path.exists(abs_path):
        return {
            "success": False,
            "has_admissions": False,
            "error": f"File not found: {abs_path}",
            "theorems_proven": [],
            "definitions_created": [],
            "verification_status": {
                "total_proofs": 0,
                "total_errors": 1,
                "total_warnings": 0,
                "success_rate": 0,
                "compilation_successful": False,
                "verification_complete": False,
                "has_admissions": False
            }
        }

    try:
        # Run Lean in the project's Lake environment so LeanNiche imports resolve.
        command, working_directory = _lean_command(abs_path)
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            cwd=working_directory
        )

        combined_output = f"{result.stdout}\n{result.stderr}"
        has_admissions = bool(_SORRY_WARNING.search(combined_output))

        # Parse the Lean file to extract theorems and definitions ONLY IF compilation succeeded
        if result.returncode == 0 and not has_admissions:
            # Compilation succeeded - extract real theorems and definitions
            theorems, definitions = parse_lean_file(abs_path)

            return {
                "success": True,
                "has_admissions": False,
                "theorems_proven": theorems,  # Only real theorems that actually exist
                "definitions_created": definitions,  # Only real definitions that actually exist
                "examples_verified": [],
                "lemmas_proven": [],
                "axioms_defined": [],
                "inductive_types": [],
                "structures_defined": [],
                "namespaces_created": [],  # Only report what actually exists
                "tactics_used": [],  # Only report tactics actually used in successful proofs
                "proof_methods": [],  # Only report methods actually used
                "mathematical_properties": [],  # Only report properties actually proven
                "computation_results": [],
                "verification_status": {
                    "total_proofs": len(theorems),  # Real count only
                    "total_errors": 0,
                    "total_warnings": 0,
                    "success_rate": 100 if theorems else 0,  # Honest success rate
                    "compilation_successful": True,
                    "verification_complete": True,
                    "has_admissions": False
                },
                "stdout": result.stdout,
                "stderr": result.stderr,
                "execution_time": 0.0
            }

        if result.returncode == 0 and has_admissions:
            # Compiler exit code is zero for sorry warnings, so treat admissions as
            # unproven rather than reporting them as verified.
            theorems, definitions = parse_lean_file(abs_path)
            admitted_lines = {
                int(match.group(1))
                for line in combined_output.splitlines()
                for match in [_SORRY_LINE.search(line)]
                if match
            }
            proven = [
                theorem for theorem in theorems
                if int(theorem["line"]) not in admitted_lines
            ]
            return {
                "success": False,
                "has_admissions": True,
                "theorems_proven": proven,
                "definitions_created": definitions,
                "admitted_theorems": [
                    theorem for theorem in theorems
                    if int(theorem["line"]) in admitted_lines
                ],
                "verification_status": {
                    "total_proofs": len(proven),
                    "total_errors": 1,
                    "total_warnings": len(admitted_lines) or 1,
                    "success_rate": 0,
                    "compilation_successful": True,
                    "verification_complete": False,
                    "has_admissions": True
                },
                "stdout": result.stdout,
                "stderr": result.stderr,
                "execution_time": 0.0,
                "error_details": [{
                    "type": "admitted_proof",
                    "message": "Lean reported declarations that use `sorry`",
                    "line": "unknown"
                }]
            }

        # Compilation failed - return honest failure results
        return {
            "success": False,
            "has_admissions": has_admissions,
            "theorems_proven": [],  # No theorems if compilation fails
            "definitions_created": [],  # No definitions if compilation fails
            "verification_status": {
                "total_proofs": 0,  # Honest: no proofs verified
                "total_errors": 1,
                "total_warnings": 0,
                "success_rate": 0,  # Honest: complete failure
                "compilation_successful": False,
                "verification_complete": False,  # Honest: verification failed
                "has_admissions": has_admissions
            },
            "stdout": result.stdout,
            "stderr": result.stderr,
            "execution_time": 0.0,
            "error_details": [{
                "type": "compilation_error",
                "message": result.stderr.strip(),
                "line": "unknown"
            }]
        }

    except Exception as e:
        return {
            "success": False,
            "has_admissions": False,
            "error": str(e),
            "theorems_proven": [],
            "definitions_created": [],
            "verification_status": {
                "total_proofs": 0,
                "total_errors": 1,
                "total_warnings": 0,
                "success_rate": 0,
                "compilation_successful": False,
                "verification_complete": False,
                "has_admissions": False
            }
        }


def parse_lean_file(file_path: str) -> tuple[list, list]:
    """
    Parse a Lean file to extract theorems and definitions.

    Args:
        file_path: Path to the Lean file

    Returns:
        Tuple of (theorems_list, definitions_list)
    """
    theorems = []
    definitions = []

    try:
        with open(file_path, 'r') as f:
            content = f.read()

        lines = content.split('\n')
        for i, line in enumerate(lines, 1):
            line = line.strip()

            # Find theorem declarations
            if line.startswith('theorem '):
                parts = line.split()
                if len(parts) >= 2:
                    theorem_name = parts[1].split('(')[0]  # Remove parameters
                    theorems.append({
                        "type": "theorem",
                        "name": theorem_name,
                        "line": str(i),
                        "context": None
                    })

            # Find definition declarations
            elif line.startswith('def '):
                parts = line.split()
                if len(parts) >= 2:
                    def_name = parts[1].split('(')[0]  # Remove parameters
                    definitions.append({
                        "type": "def",
                        "name": def_name,
                        "line": str(i),
                        "context": None
                    })

    except Exception as e:
        print(f"Error parsing Lean file: {e}")

    return theorems, definitions


def main() -> int:
    """Main verification function."""
    if len(sys.argv) != 3:
        print("Usage: python verify_lean_proofs.py <lean_file> <output_prefix>")
        return 1

    lean_file = sys.argv[1]
    prefix = sys.argv[2]

    print(f"🔍 Verifying Lean proofs in: {lean_file}")
    print(f"📊 Output prefix: {prefix}")

    # Perform verification
    results = run_lean_verification(lean_file)

    # Generate timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Create output directory
    output_dir = Path(lean_file).parent
    output_dir.mkdir(exist_ok=True)

    # Save comprehensive results
    comprehensive_file = output_dir / f"{prefix}_comprehensive_summary_{timestamp}.json"
    with open(comprehensive_file, 'w') as f:
        json.dump({
            "execution_info": {
                "timestamp": timestamp,
                "prefix": prefix,
                "success": results["success"]
            },
            "complete_results": {
                "success": results["success"],
                "result": results
            },
            "saved_files": {
                "theorems": f"{prefix}_theorems_{timestamp}.json",
                "definitions": f"{prefix}_definitions_{timestamp}.json",
                "verification": f"{prefix}_verification_{timestamp}.json",
                "performance": f"{prefix}_performance_{timestamp}.json"
            }
        }, f, indent=2)

    # Save individual result files
    theorems_file = output_dir / f"{prefix}_theorems_{timestamp}.json"
    with open(theorems_file, 'w') as f:
        json.dump(results, f, indent=2)

    definitions_file = output_dir / f"{prefix}_definitions_{timestamp}.json"
    with open(definitions_file, 'w') as f:
        json.dump(results, f, indent=2)

    verification_file = output_dir / f"{prefix}_verification_{timestamp}.json"
    with open(verification_file, 'w') as f:
        json.dump(results["verification_status"], f, indent=2)

    performance_file = output_dir / f"{prefix}_performance_{timestamp}.json"
    with open(performance_file, 'w') as f:
        json.dump({
            "performance_metrics": [
                {
                    "metric": "execution_time",
                    "value": results.get("execution_time", 0.0),
                    "unit": "seconds"
                }
            ],
            "execution_time": results.get("execution_time", 0.0),
            "stdout_length": len(results.get("stdout", "")),
            "stderr_length": len(results.get("stderr", ""))
        }, f, indent=2)

    # Print summary
    print("\n📋 VERIFICATION RESULTS")
    print(f"✅ Success: {results['success']}")
    print(f"📚 Theorems Proven: {len(results['theorems_proven'])}")
    print(f"🏗️  Definitions Created: {len(results['definitions_created'])}")
    print(f"⚡ Compilation: {'✅ Success' if results['verification_status']['compilation_successful'] else '❌ Failed'}")
    print(f"🚫 Admitted proofs: {'⚠️ Yes' if results.get('has_admissions') else 'No'}")

    if not results["success"] and "error" in results:
        print(f"❌ Error: {results['error']}")

    print(f"\n💾 Results saved with prefix: {prefix}_{timestamp}")
    print(f"📁 Location: {output_dir}")
    return 0 if results["success"] else 1


if __name__ == "__main__":
    sys.exit(main())
