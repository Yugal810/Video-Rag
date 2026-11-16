package com.yugal.videorag.search;

import java.util.Locale;

public enum SearchMode {
    ALL, VISUAL, SPEECH;

    public String value() {
        return name().toLowerCase(Locale.ROOT);
    }
}
