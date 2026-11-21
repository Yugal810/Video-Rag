package com.yugal.videorag.web;

import java.util.Locale;

import com.yugal.videorag.search.SearchMode;
import org.springframework.core.convert.converter.Converter;
import org.springframework.stereotype.Component;

/** Lets the URL use mode=visual while the code uses SearchMode.VISUAL. */
@Component
class SearchModeConverter implements Converter<String, SearchMode> {

    @Override
    public SearchMode convert(String value) {
        return SearchMode.valueOf(value.strip().toUpperCase(Locale.ROOT));
    }
}
