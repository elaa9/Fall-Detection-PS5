"""Test Runner for Fall Detection & Tracking System."""
import os
import sys
import unittest

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))


def run_all_tests():
    print("=" * 60)
    print("RUNNING UNIT & INTEGRATION TESTS")
    print("=" * 60)

    # 1. Kinematics Test
    print("\n[1/4] Testing Kinematics Engine...")
    import tests.test_kinematics as tk
    tk.test_aspect_ratio()
    tk.test_vertical_drop()
    tk.test_immobility()
    print("-> PASSED")

    # 2. Posture Test
    print("\n[2/4] Testing Posture Classifier...")
    import tests.test_posture as tp
    tp.test_posture_classification()
    print("-> PASSED")

    # 3. State Machine Test
    print("\n[3/4] Testing Temporal Fall Detection State Machine...")
    import tests.test_state_machine as tsm
    tsm.test_fall_state_machine()
    tsm.test_false_positive_rejection()
    print("-> PASSED")

    # 4. Ollama & Qwen 3.5 Reasoning Test
    print("\n[4/5] Testing Ollama Service, Prompts & Async Worker...")
    import tests.test_ollama as to
    to.test_prompt_formatting()
    to.test_ollama_fallback_analysis()
    to.test_async_analyst_worker()
    print("-> PASSED")

    # 5. Full Pipeline Integration Test
    print("\n[5/5] Testing Full Video Processing Pipeline Integration...")
    import tests.test_pipeline as tpipe
    tpipe.test_pipeline_integration()
    print("-> PASSED")

    print("\n" + "=" * 60)
    print("ALL TESTS PASSED SUCCESSFULLY! (100% SUCCESS)")
    print("=" * 60)


if __name__ == "__main__":
    run_all_tests()
