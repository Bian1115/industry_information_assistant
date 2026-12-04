"""验证 DeepSeek 凭据只进入其官方客户端，缺失时不误用阿里云凭据。"""
import os
import unittest
from unittest.mock import patch

from service.nli_api import resolve_nli_api


class VerificationCredentialTests(unittest.TestCase):
    def test_deepseek_has_separate_key_address_and_thinking_parameter(self):
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "deepseek-test-secret",
                                    "DASHSCOPE_API_KEY": "aliyun-test-secret",
                                    "LLM_BASE_URL": "https://aliyun.example.test/v1"}, clear=True):
            config = resolve_nli_api("deepseek-v4-pro")
        self.assertEqual(config.api_key, "deepseek-test-secret")
        self.assertEqual(config.base_url, "https://api.deepseek.com")
        self.assertEqual(config.extra_body, {"thinking": {"type": "disabled"}})
        self.assertNotIn("deepseek-test-secret", repr(config))

    def test_missing_deepseek_key_does_not_fall_back_to_aliyun(self):
        with patch.dict(os.environ, {"DASHSCOPE_API_KEY": "aliyun-test-secret"}, clear=True):
            with self.assertRaisesRegex(ValueError, "DEEPSEEK_API_KEY"):
                resolve_nli_api("deepseek-v4-pro")

    def test_existing_qwen_selection_uses_only_aliyun_configuration(self):
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "deepseek-test-secret",
                                    "DASHSCOPE_API_KEY": "aliyun-test-secret",
                                    "LLM_BASE_URL": "https://aliyun.example.test/v1"}, clear=True):
            config = resolve_nli_api("qwen3-max")
        self.assertEqual(config.api_key, "aliyun-test-secret")
        self.assertEqual(config.base_url, "https://aliyun.example.test/v1")
        self.assertEqual(config.extra_body, {"enable_thinking": False})


if __name__ == "__main__":
    unittest.main()
