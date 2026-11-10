package com.yugal.videorag;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.boot.context.properties.ConfigurationPropertiesScan;

@SpringBootApplication
@ConfigurationPropertiesScan
public class VideoragApplication {

    public static void main(String[] args) {
        SpringApplication.run(VideoragApplication.class, args);
    }
}
