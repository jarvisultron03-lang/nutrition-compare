from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from nutrition_label_scanner.api.app import create_app
from nutrition_label_scanner.config.settings import Settings


def create_settings(**overrides) -> Settings:
    return Settings(_env_file=None, **overrides)


def create_fake_factories():
    detector = Mock(name="detector")
    ocr_engine = Mock(name="ocr_engine")

    detector_factory = Mock(return_value=detector)
    ocr_factory = Mock(return_value=ocr_engine)

    return (
        detector,
        ocr_engine,
        detector_factory,
        ocr_factory,
    )


def test_models_initialize_only_during_application_startup():
    (
        detector,
        ocr_engine,
        detector_factory,
        ocr_factory,
    ) = create_fake_factories()

    app = create_app(
        create_settings(),
        detector_factory=detector_factory,
        ocr_factory=ocr_factory,
    )

    detector_factory.assert_not_called()
    ocr_factory.assert_not_called()

    with TestClient(app):
        detector_factory.assert_called_once_with(
            weights_path=Settings(_env_file=None).yolo_weights_path,
            confidence_threshold=0.25,
            image_size=640,
            device="cpu",
        )
        ocr_factory.assert_called_once_with(
            use_doc_orientation_classify=True,
            use_doc_unwarping=False,
            use_textline_orientation=True,
        )

        assert app.state.detector is detector
        assert app.state.ocr_engine is ocr_engine
        assert app.state.extractor is None
        assert app.state.openai_client is None


def test_custom_ocr_settings_are_passed_during_application_startup():
    (
        _,
        _,
        detector_factory,
        ocr_factory,
    ) = create_fake_factories()

    settings = create_settings(
        ocr_use_doc_orientation_classify=False,
        ocr_use_doc_unwarping=True,
        ocr_use_textline_orientation=False,
    )

    app = create_app(
        settings,
        detector_factory=detector_factory,
        ocr_factory=ocr_factory,
    )

    with TestClient(app):
        ocr_factory.assert_called_once_with(
            use_doc_orientation_classify=False,
            use_doc_unwarping=True,
            use_textline_orientation=False,
        )


def test_openai_is_not_initialized_without_configuration():
    (
        _,
        _,
        detector_factory,
        ocr_factory,
    ) = create_fake_factories()

    openai_client_factory = Mock()
    extractor_factory = Mock()

    app = create_app(
        create_settings(),
        detector_factory=detector_factory,
        ocr_factory=ocr_factory,
        openai_client_factory=openai_client_factory,
        extractor_factory=extractor_factory,
    )

    with TestClient(app):
        assert app.state.extractor is None
        assert app.state.openai_client is None

    openai_client_factory.assert_not_called()
    extractor_factory.assert_not_called()


def test_openai_client_and_extractor_are_initialized_and_client_is_closed():
    (
        _,
        _,
        detector_factory,
        ocr_factory,
    ) = create_fake_factories()

    settings = create_settings(
        openai_api_key="fake-test-key",
        openai_model="fake-test-model",
    )

    client = Mock(name="openai_client")
    extractor = Mock(name="extractor")

    openai_client_factory = Mock(return_value=client)
    extractor_factory = Mock(return_value=extractor)

    app = create_app(
        settings,
        detector_factory=detector_factory,
        ocr_factory=ocr_factory,
        openai_client_factory=openai_client_factory,
        extractor_factory=extractor_factory,
    )

    with TestClient(app):
        openai_client_factory.assert_called_once_with(
            api_key="fake-test-key",
            timeout=60.0,
            max_retries=2,
        )
        extractor_factory.assert_called_once_with(
            model="fake-test-model",
            client=client,
        )

        assert app.state.openai_client is client
        assert app.state.extractor is extractor

        client.close.assert_not_called()

    client.close.assert_called_once_with()


def test_openai_client_is_closed_if_extractor_initialization_fails():
    (
        _,
        _,
        detector_factory,
        ocr_factory,
    ) = create_fake_factories()

    settings = create_settings(
        openai_api_key="fake-test-key",
        openai_model="fake-test-model",
    )

    client = Mock(name="openai_client")

    openai_client_factory = Mock(return_value=client)
    extractor_factory = Mock(
        side_effect=RuntimeError("Simulated extractor initialization failure")
    )

    app = create_app(
        settings,
        detector_factory=detector_factory,
        ocr_factory=ocr_factory,
        openai_client_factory=openai_client_factory,
        extractor_factory=extractor_factory,
    )

    with (
        pytest.raises(
            RuntimeError,
            match="Simulated extractor initialization failure",
        ),
        TestClient(app),
    ):
        pass

    client.close.assert_called_once_with()


def test_detector_initialization_failure_aborts_startup():
    detector_factory = Mock(
        side_effect=RuntimeError("Simulated detector initialization failure")
    )
    ocr_factory = Mock()

    app = create_app(
        create_settings(),
        detector_factory=detector_factory,
        ocr_factory=ocr_factory,
    )

    with (
        pytest.raises(
            RuntimeError,
            match="Simulated detector initialization failure",
        ),
        TestClient(app),
    ):
        pass

    ocr_factory.assert_not_called()


def test_ocr_initialization_failure_aborts_startup():
    detector = Mock(name="detector")
    detector_factory = Mock(return_value=detector)
    ocr_factory = Mock(side_effect=RuntimeError("Simulated OCR initialization failure"))

    app = create_app(
        create_settings(),
        detector_factory=detector_factory,
        ocr_factory=ocr_factory,
    )

    with (
        pytest.raises(
            RuntimeError,
            match="Simulated OCR initialization failure",
        ),
        TestClient(app),
    ):
        pass

    detector_factory.assert_called_once()
    ocr_factory.assert_called_once()


def test_gemini_client_and_extractor_are_initialized_and_client_is_closed():
    (
        _,
        _,
        detector_factory,
        ocr_factory,
    ) = create_fake_factories()

    settings = create_settings(
        gemini_api_key="fake-gemini-test-key",
        gemini_model="gemini-test-model",
        gemini_timeout=45.0,
    )

    client = Mock(name="gemini_client")
    extractor = Mock(name="gemini_extractor")

    gemini_client_factory = Mock(return_value=client)
    extractor_factory = Mock(return_value=extractor)

    app = create_app(
        settings,
        detector_factory=detector_factory,
        ocr_factory=ocr_factory,
        gemini_client_factory=gemini_client_factory,
        extractor_factory=extractor_factory,
    )

    with TestClient(app):
        gemini_client_factory.assert_called_once_with(
            api_key="fake-gemini-test-key",
            http_options={"timeout": 45000},
        )
        extractor_factory.assert_called_once_with(
            model="gemini-test-model",
            client=client,
        )

        assert app.state.gemini_client is client
        assert app.state.openai_client is None
        assert app.state.extractor is extractor

        client.close.assert_not_called()

    client.close.assert_called_once_with()


def test_gemini_client_is_closed_if_extractor_initialization_fails():
    (
        _,
        _,
        detector_factory,
        ocr_factory,
    ) = create_fake_factories()

    settings = create_settings(
        gemini_api_key="fake-gemini-test-key",
    )

    client = Mock(name="gemini_client")
    gemini_client_factory = Mock(return_value=client)
    extractor_factory = Mock(
        side_effect=RuntimeError("Simulated extractor initialization failure")
    )

    app = create_app(
        settings,
        detector_factory=detector_factory,
        ocr_factory=ocr_factory,
        gemini_client_factory=gemini_client_factory,
        extractor_factory=extractor_factory,
    )

    with (
        pytest.raises(
            RuntimeError,
            match="Simulated extractor initialization failure",
        ),
        TestClient(app),
    ):
        pass

    client.close.assert_called_once_with()


def test_gemini_takes_precedence_when_both_providers_are_configured():
    (
        _,
        _,
        detector_factory,
        ocr_factory,
    ) = create_fake_factories()

    settings = create_settings(
        gemini_api_key="fake-gemini-test-key",
        openai_api_key="fake-openai-test-key",
        openai_model="openai-test-model",
    )

    gemini_client = Mock(name="gemini_client")
    gemini_client_factory = Mock(return_value=gemini_client)
    openai_client_factory = Mock(name="openai_client_factory")
    extractor = Mock(name="gemini_extractor")
    extractor_factory = Mock(return_value=extractor)

    app = create_app(
        settings,
        detector_factory=detector_factory,
        ocr_factory=ocr_factory,
        gemini_client_factory=gemini_client_factory,
        openai_client_factory=openai_client_factory,
        extractor_factory=extractor_factory,
    )

    with TestClient(app):
        gemini_client_factory.assert_called_once()
        openai_client_factory.assert_not_called()
        assert app.state.extractor is extractor
        assert app.state.gemini_client is gemini_client
        assert app.state.openai_client is None

    gemini_client.close.assert_called_once_with()
