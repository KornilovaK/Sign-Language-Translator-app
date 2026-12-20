package com.google.mediapipe.examples.hands;

import android.net.Uri;
import android.os.Bundle;
import android.view.View;
import android.widget.EditText;
import android.widget.VideoView;
import androidx.appcompat.app.AppCompatActivity;
import java.util.Locale;

public class DictionaryActivity extends AppCompatActivity {
  @Override
  protected void onCreate(Bundle state) {
    super.onCreate(state);
    setContentView(R.layout.activity_dictionary);
    EditText input = findViewById(R.id.editTextTextPersonName);
    VideoView video = findViewById(R.id.videoView);
    video.setVisibility(View.GONE);
    findViewById(R.id.button).setOnClickListener(view -> {
      // Preserve the original single-clip behavior for multi-word input.
      int clip = 0;
      for (String word : input.getText().toString().toLowerCase(Locale.ROOT).split("\\s+")) {
        int match = lookup(word);
        if (match != 0) clip = match;
      }
      if (clip != 0) {
        video.setVideoURI(Uri.parse("android.resource://" + getPackageName() + "/" + clip));
        video.setVisibility(View.VISIBLE);
        video.start();
      }
    });
    findViewById(R.id.button2).setOnClickListener(view -> finish());
  }

  private static int lookup(String word) {
    switch (word) {
      case "ты":
      case "тебя":
      case "тобой":
        return R.raw.you;
      case "привет":
        return R.raw.hello;
      case "до":
        return R.raw.bye;
      case "здравствуйте":
        return R.raw.hi;
      case "любить":
      case "любишь":
      case "любите":
        return R.raw.love;
      case "зовут":
        return R.raw.name;
      case "где":
        return R.raw.where;
      case "как":
        return R.raw.how;
      case "познакомиться":
        return R.raw.meet;
      case "можно":
        return R.raw.may;
      case "дела":
        return R.raw.whatsup;
      case "я":
      case "меня":
      case "мне":
        return R.raw.i;
      case "школе":
        return R.raw.school;
      case "учиться":
      case "учитесь":
      case "учишься":
        return R.raw.study;
      default:
        return 0;
    }
  }
}
